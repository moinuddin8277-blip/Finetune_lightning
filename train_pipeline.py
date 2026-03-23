#!/usr/bin/env python3
"""
train_pipeline.py — Power Native Fine-Tuning Pipeline (Final)
═══════════════════════════════════════════════════════════════
Platform  : LightningAI (testing) → Azure A100 (production)
Model     : Qwen2.5-Coder-7B-Instruct via Unsloth (4-bit QLoRA)
Evaluation: evaluation_engine/ scripts (unchanged)
Tracking  : MLflow → Azure ML Studio | Gradio (local LightningAI)

Pipeline Steps:
  STEP 1 → Data Loading    — local (cloned repos) or GitHub API
  STEP 1 → Long-CoT Aug.  — augment 25% DAX+MQuery with reasoning traces
  STEP 2 → Tokenization   — Qwen2.5 AutoTokenizer → ChatML → token stats
  STEP 3 → Model Loading  — local path / HuggingFace / Azure Blob
  STEP 4a→ Baseline Eval  — Qwen Q8_0/Q2_K (before fine-tuning)
  STEP 4b→ Benchmark Eval — Groq 120B / Claude (ceiling benchmark)
  STEP 5 → Fine-Tuning    — Unsloth QLoRA + SFTTrainer + callbacks
  STEP 6 → Post-FT Eval   — Qwen + LoRA (after fine-tuning)
  STEP 7 → MLflow Artifacts — adapter, configs, results, comparison

Usage:
  python train_pipeline.py --config configs/training_config.yaml
  python train_pipeline.py --config configs/training_config.yaml --skip_eval
  python train_pipeline.py --config configs/training_config.yaml --finetune_only
  python train_pipeline.py --config configs/training_config.yaml \\
      --resume_from_checkpoint outputs/checkpoints/checkpoint-2500
"""

import argparse, gc, logging, os, sys, threading
from pathlib import Path

import mlflow, torch, yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.logging import RichHandler

load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(message)s", datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)],
)
logger  = logging.getLogger("powernative")
console = Console()

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation_engine"))

# ── Pipeline imports ──────────────────────────────────────────────────────────
from src.data.data_loader          import load_all_data
from src.data.long_cot             import augment_jsonl_files
from src.data.validator            import validate_and_split
from src.data.pdf_processor        import process_pdfs
from src.data.tokenizer_pipeline   import load_tokenizer, run_tokenization
from src.data.dataset_builder      import build_dataset
from src.training.model_loader     import load_model_and_tokenizer, save_lora_adapter
from src.training.trainer          import build_trainer
from src.evaluation.eval_bridge    import (
    run_baseline_evaluation, run_benchmark_evaluation, run_postft_evaluation,
)
from src.monitoring.hardware_monitor import HardwareMonitor, start_hw_monitor_thread
from src.monitoring.mlflow_logger  import (
    setup_mlflow_experiment, log_dataset_sha256, log_run_parameters,
    log_eval_decoding_version, register_training_artifacts,
)
from src.monitoring.gradio_dashboard import launch_in_background, update_state


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _banner(step: str, title: str):
    console.rule(f"[bold blue]{step}  {title}")


def _resolve_base_model(model_cfg: dict) -> str:
    src = model_cfg.get("source", "huggingface")
    if src == "local":
        return model_cfg.get("local_model_path", model_cfg.get("hf_model_id", "Qwen/Qwen2.5-Coder-7B-Instruct"))
    elif src == "azure_blob":
        return model_cfg.get("azure_blob", {}).get("local_download_dir", model_cfg.get("hf_model_id", "Qwen/Qwen2.5-Coder-7B-Instruct"))
    return model_cfg.get("hf_model_id", "Qwen/Qwen2.5-Coder-7B-Instruct")


def _merge_pdf_to_train(pdf_jsonl: str, processed_dir: str, seed: int = 42):
    import json, random
    rng = random.Random(seed)
    train_path = Path(processed_dir) / "train.jsonl"
    val_path   = Path(processed_dir) / "validation.jsonl"
    with open(pdf_jsonl) as f_in, \
         open(train_path, "a", encoding="utf-8") as f_train, \
         open(val_path,   "a", encoding="utf-8") as f_val:
        for line in f_in:
            line = line.strip()
            if line:
                (f_train if rng.random() < 0.9 else f_val).write(line + "\n")


def _print_comparison(baseline, benchmark, post_ft):
    console.print("\n[bold]" + "=" * 70)
    console.print("[bold]EVALUATION COMPARISON — Baseline | Benchmark | Post-FT")
    console.print("[bold]" + "=" * 70)
    for label, result in [("Baseline  ", baseline or {}),
                           ("Benchmark ", benchmark or {}),
                           ("Post-FT   ", post_ft)]:
        if not result or "error" in result: continue
        ps = result.get("pillar_scores", {})
        console.print(
            f"[bold]{label}[/bold] | "
            f"Overall: [green]{result.get('overall_pct', 0):.1f}%[/green] | "
            f"DAX: {ps.get('DAX', 0)*100:.1f}% | "
            f"M-Q: {ps.get('M_QUERY', 0)*100:.1f}% | "
            f"Visual: {ps.get('Visual', 0)*100:.1f}% | "
            f"RAGAS: {ps.get('RAGAS', 0)*100:.1f}%")
    console.print("[bold]" + "=" * 70)


def run_pipeline(
    config_path: str,
    resume_from_checkpoint: str | None = None,
    skip_eval: bool = False,
    finetune_only: bool = False,
    checkpoint_dir: str | None = None,
    adapter_dir: str | None = None,
) -> None:

    cfg          = load_config(config_path)
    data_cfg     = cfg.get("data", {})
    model_cfg    = cfg.get("model", {})
    lora_cfg     = cfg.get("lora", {})
    training_cfg = cfg.get("training", {})
    token_cfg    = cfg.get("tokenization", {})
    output_cfg   = cfg.get("output", {})
    prompt_cfg   = cfg.get("prompt", {})
    eval_cfg     = cfg.get("evaluation", {})
    gradio_cfg   = cfg.get("gradio", {})
    cot_cfg      = data_cfg.get("long_cot", {})
    local_paths  = data_cfg.get("local_paths", {})

    # Paths
    raw_dir       = local_paths.get("raw_dir", "data/raw")
    processed_dir = local_paths.get("processed_dir", "data/processed")
    docs_dir      = local_paths.get("docs_dir", "data/docs")
    out_ckpt      = checkpoint_dir or training_cfg.get("output_dir", "outputs/checkpoints")
    out_adapter   = adapter_dir    or output_cfg.get("lora_adapter_dir", "outputs/lora_adapter")
    results_dir   = eval_cfg.get("results_dir", "outputs/results")
    eval_dec_path = "configs/eval_decoding.yaml"

    for d in [raw_dir, processed_dir, docs_dir, out_ckpt, out_adapter,
              results_dir, f"{results_dir}/baseline",
              f"{results_dir}/benchmark", f"{results_dir}/post_ft"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    max_length    = token_cfg.get("max_length", 4096)
    system_prompt = prompt_cfg.get("system_prompt",
        "You are a Power BI engineering assistant. Answer precisely and only with what is asked.").strip()
    prompt_version = prompt_cfg.get("version", "v1")
    seed           = cfg.get("seed", 42)
    conf_threshold = data_cfg.get("confidence_threshold", 0.7)
    base_model     = _resolve_base_model(model_cfg)
    groq_api_key   = os.environ.get("GROQ_API_KEY", "")
    anthropic_key  = os.environ.get("ANTHROPIC_API_KEY", "")
    skip_ragas     = eval_cfg.get("skip_ragas", False)

    # ── Gradio dashboard (background thread) ──────────────────────────────────
    if gradio_cfg.get("enabled", True):
        launch_in_background(
            config_path = config_path,
            results_dir = results_dir,
            port        = gradio_cfg.get("port", 7860),
            share       = gradio_cfg.get("share", False),
        )
        console.print(f"\n[green]Gradio dashboard: http://localhost:{gradio_cfg.get('port', 7860)}[/green]")

    # ── MLflow ────────────────────────────────────────────────────────────────
    setup_mlflow_experiment(cfg)

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        logger.info("MLflow run ID: %s", run_id)
        logger.info("Azure ML Studio → Jobs → [this job] → Metrics / Outputs / Params")
        log_run_parameters(cfg)
        mlflow.log_param("config_path",   config_path)
        mlflow.log_param("base_model",    base_model)
        mlflow.log_param("data_mode",     data_cfg.get("mode", "local"))
        mlflow.log_param("baseline_model",  eval_cfg.get("baseline_model", "q8_0"))
        mlflow.log_param("benchmark_model", eval_cfg.get("benchmark_model", "groq_120b"))
        mlflow.log_param("long_cot_enabled", cot_cfg.get("enabled", True))
        log_eval_decoding_version(eval_dec_path)
        update_state(training_active=True, start_time=__import__("time").time(),
                     config=cfg, total_steps=training_cfg.get("num_train_epochs", 3) * 100)

        # ══════════════════════════════════════════════════════════════════════
        # STEP 1 — DATA LOADING + LONG-CoT AUGMENTATION
        # ══════════════════════════════════════════════════════════════════════
        _banner("STEP 1", "Data Loading + Long-CoT Augmentation")

        all_paths = load_all_data(cfg)
        log_dataset_sha256(all_paths)

        if cot_cfg.get("enabled", True):
            all_paths = augment_jsonl_files(
                input_paths = all_paths,
                output_dir  = raw_dir,
                fraction    = cot_cfg.get("fraction", 0.25),
                seed        = seed,
            )

        # Tokenizer for validation (no model loading yet)
        pre_tokenizer = load_tokenizer(base_model)

        val_stats = validate_and_split(
            input_paths=all_paths, output_dir=processed_dir,
            tokenizer=pre_tokenizer, max_length=max_length,
            confidence_threshold=conf_threshold,
            train_split=data_cfg.get("train_split", 0.8),
            val_split  =data_cfg.get("val_split",   0.1),
            seed=seed,
        )
        logger.info("Validation: %d accepted | train=%d val=%d test=%d | dup=%.2f%%",
                    val_stats["accepted"], val_stats.get("train_count", 0),
                    val_stats.get("validation_count", 0), val_stats.get("test_count", 0),
                    val_stats.get("duplicate_rate_pct", 0))

        # Schema PDFs
        if Path(docs_dir).exists():
            pdf_files = [p.name for p in Path(docs_dir).glob("*.pdf")]
            if pdf_files:
                pdf_out   = str(Path(processed_dir) / "pdf_samples.jsonl")
                pdf_count = process_pdfs(
                    pdf_dir=docs_dir, pdf_filenames=pdf_files,
                    output_jsonl=pdf_out,
                    chunk_tokens=data_cfg.get("pdf_chunk_tokens", 512),
                    overlap=data_cfg.get("pdf_chunk_overlap", 64),
                    system_prompt=system_prompt,
                )
                if pdf_count > 0:
                    _merge_pdf_to_train(pdf_out, processed_dir, seed=seed)
                    logger.info("PDF samples merged: %d", pdf_count)

        # ══════════════════════════════════════════════════════════════════════
        # STEP 2 — TOKENIZATION
        # ══════════════════════════════════════════════════════════════════════
        _banner("STEP 2", "Tokenization — Qwen2.5 AutoTokenizer → ChatML → Token Stats")

        token_stats = run_tokenization(
            processed_dir=processed_dir, tokenizer=pre_tokenizer,
            max_length=max_length, system_prompt=system_prompt,
            output_dir=processed_dir,
        )
        logger.info("Tokenization | train_tokens=%d | val_tokens=%d",
                    token_stats.get("train_stats", {}).get("total_tokens", 0),
                    token_stats.get("validation_stats", {}).get("total_tokens", 0))
        del pre_tokenizer
        gc.collect()

        dataset = build_dataset(
            train_jsonl=str(Path(processed_dir) / "train.jsonl"),
            val_jsonl  =str(Path(processed_dir) / "validation.jsonl"),
            system_prompt=system_prompt, output_dir=processed_dir,
            seed=seed, prompt_version=prompt_version,
        )
        logger.info("Dataset: train=%d val=%d", len(dataset["train"]), len(dataset["validation"]))

        # ══════════════════════════════════════════════════════════════════════
        # STEP 3 — MODEL LOADING
        # ══════════════════════════════════════════════════════════════════════
        _banner("STEP 3", f"Model Loading — {model_cfg.get('source','local').upper()}")
        model, tokenizer = load_model_and_tokenizer(model_cfg, lora_cfg)

        # ══════════════════════════════════════════════════════════════════════
        # STEP 4 — BASELINE + BENCHMARK EVALUATION (before fine-tuning)
        # ══════════════════════════════════════════════════════════════════════
        baseline_result  = None
        benchmark_result = None

        if not skip_eval and not finetune_only:
            bm_label = eval_cfg.get("baseline_model", "q8_0")
            _banner("STEP 4a", f"Baseline Eval — Qwen {bm_label.upper()}")
            baseline_result = run_baseline_evaluation(
                eval_cfg=eval_cfg, results_dir=results_dir,
                skip_ragas=skip_ragas, groq_api_key=groq_api_key)
            logger.info("Baseline | overall=%.1f%%", baseline_result.get("overall_pct", 0))

            bm_model = eval_cfg.get("benchmark_model", "groq_120b")
            _banner("STEP 4b", f"Benchmark Eval — {bm_model}")
            benchmark_result = run_benchmark_evaluation(
                eval_cfg=eval_cfg, results_dir=results_dir,
                skip_ragas=skip_ragas, groq_api_key=groq_api_key)
            logger.info("Benchmark | overall=%.1f%%", benchmark_result.get("overall_pct", 0))

        # ══════════════════════════════════════════════════════════════════════
        # STEP 5 — FINE-TUNING
        # ══════════════════════════════════════════════════════════════════════
        _banner("STEP 5", "QLoRA Fine-Tuning — Unsloth + SFTTrainer")
        update_state(training_active=True)

        trainer = build_trainer(
            model=model, tokenizer=tokenizer, dataset=dataset,
            training_cfg=training_cfg, output_dir=out_ckpt,
            max_seq_length=max_length,
            resume_from_checkpoint=resume_from_checkpoint,
        )

        hw_monitor = HardwareMonitor(gpu_index=0)
        stop_hw    = threading.Event()
        hw_thread  = start_hw_monitor_thread(hw_monitor, stop_hw, interval_sec=30)

        logger.info("trainer.train(resume=%s)", resume_from_checkpoint)
        train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)

        stop_hw.set()
        hw_thread.join(timeout=10)
        update_state(training_active=False)

        mlflow.log_metric("train/final_loss",  train_result.training_loss)
        mlflow.log_metric("train/runtime_sec", train_result.metrics.get("train_runtime", 0))
        logger.info("Fine-tuning done | loss=%.4f | runtime=%.0fs",
                    train_result.training_loss, train_result.metrics.get("train_runtime", 0))

        save_lora_adapter(model, tokenizer, out_adapter)

        # Free GPU memory before post-FT evaluation
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ══════════════════════════════════════════════════════════════════════
        # STEP 6 — POST-FT EVALUATION
        # ══════════════════════════════════════════════════════════════════════
        if not skip_eval and not finetune_only:
            _banner("STEP 6", "Post-FT Evaluation — Qwen + LoRA → evaluation_engine")
            post_ft_result = run_postft_evaluation(
                eval_cfg=eval_cfg, adapter_path=out_adapter,
                results_dir=results_dir, skip_ragas=skip_ragas,
                groq_api_key=groq_api_key)
            logger.info("Post-FT | overall=%.1f%%", post_ft_result.get("overall_pct", 0))
            _print_comparison(baseline_result, benchmark_result, post_ft_result)
            import json
            mlflow.log_dict(
                {"baseline": baseline_result or {}, "benchmark": benchmark_result or {},
                 "post_ft": post_ft_result},
                "evaluation_comparison.json")

        # ══════════════════════════════════════════════════════════════════════
        # STEP 7 — MLFLOW ARTIFACTS
        # ══════════════════════════════════════════════════════════════════════
        _banner("STEP 7", "MLflow Artifact Registration")
        register_training_artifacts(
            adapter_dir=out_adapter, tokenizer_dir=out_adapter,
            config_path=config_path, processed_dir=processed_dir,
            eval_decoding_path=eval_dec_path,
        )

        console.rule("[bold green]Pipeline Complete ✓")
        logger.info("LoRA adapter   : %s", out_adapter)
        logger.info("Checkpoints    : %s", out_ckpt)
        logger.info("Results        : %s", results_dir)
        logger.info("MLflow run     : %s", run_id)
        logger.info("Gradio UI      : http://localhost:%d", gradio_cfg.get("port", 7860))
        logger.info("Azure ML Studio → Jobs → [this job] → Metrics / Outputs")
        logger.info("Streamlit eval → cd evaluation_engine && streamlit run dashboard.py")


def main():
    parser = argparse.ArgumentParser(description="Power Native Fine-Tuning Pipeline")
    parser.add_argument("--config",  default="configs/training_config.yaml")
    parser.add_argument("--resume_from_checkpoint", default=None,
        help="Explicit checkpoint path — NEVER pass True")
    parser.add_argument("--skip_eval",      action="store_true",
        help="Skip all evaluation stages")
    parser.add_argument("--finetune_only",  action="store_true",
        help="Fine-tuning only — skip eval completely")
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--adapter_dir",    default=None)
    args = parser.parse_args()

    run_pipeline(
        config_path            = args.config,
        resume_from_checkpoint = args.resume_from_checkpoint,
        skip_eval              = args.skip_eval,
        finetune_only          = args.finetune_only,
        checkpoint_dir         = args.checkpoint_dir,
        adapter_dir            = args.adapter_dir,
    )


if __name__ == "__main__":
    main()
