# Power Native — Execution Guide
# Lightning AI (testing) → Azure ML A100 (production)

## Quick Start (Lightning AI)

```bash
# 1. Clone data repo into the studio
git clone https://github.com/Vsravanthi02/pbi_dataset \
  /teamspace/studios/this_studio/pbi_dataset

# 2. Install dependencies
cd /path/to/powernative_v_final
pip install -r requirements.txt

# 3. Set API keys
cp .env.template .env
# Edit .env → set ANTHROPIC_API_KEY

# 4. Point config to cloned data
# Edit configs/training_config.yaml:
#   data.local.raw_dir: "/teamspace/studios/this_studio/pbi_dataset/new_pipeline_output_without_description/pipeline_output"

# 5. Run full pipeline
python train_pipeline.py --config configs/training_config.yaml

# 6. Skip baseline for fast dev iteration
python train_pipeline.py --config configs/training_config.yaml --skip_baseline

# 7. Resume from checkpoint
python train_pipeline.py --config configs/training_config.yaml \
  --resume_from_checkpoint outputs/checkpoints/checkpoint-2500
```

## Pipeline Flow

```
STEP 1  Data Loading      GitHub API or local clone + schema JSONL (d3/dax_svg/python/r/vega/vegalite)
STEP 1  Validation        JSON integrity, unicode, confidence filter (≥0.7), MD5 dedup, 80/10/10 split
STEP 2  Tokenization      ChatML format, per-split token stats → MLflow
STEP 3  Model Loading     Qwen2.5-Coder-7B 8-bit (Unsloth FastLanguageModel + QLoRA r=32 α=64)
STEP 4a Baseline Eval     Qwen base model on 10 benchmark prompts
          Metrics: Pass@1/5/10, CodeBLEU, P/R/F1/Accuracy (DAX+MQ+Visual),
                   RAGAS (Claude judge), Perplexity (FP16), Observability
STEP 4b Benchmark Eval    Claude claude-sonnet-4-6 on same 10 prompts (ceiling reference)
STEP 5  Fine-Tuning       SFTTrainer + NaN/Inf abort + callbacks → LoRA adapter
STEP 6  Post-FT Eval      Same Qwen + LoRA on same 10 prompts
          + significance test vs baseline (scipy t-test, p<0.05)
STEP 6  MLflow Artifacts  lora_adapter, configs, eval results
```

## Standalone Evaluation Commands

```bash
# Baseline only
python src/evaluation/evaluator.py  # use CLI args (see evaluator.py main())

# Check MLflow UI locally
mlflow ui --port 5000
# Open http://localhost:5000
# Experiments → powernative-qwen25-finetune → Metrics
```

## MLflow Metrics Structure

| Prefix | Metrics |
|---|---|
| `dax/` | pass_at_1, pass_at_5, pass_at_10, codebleu, syntax_pass, hallucination_rate, precision, recall, f1_score, accuracy |
| `mquery/` | pass_at_1, bleu, syntax_pass, precision, recall, f1_score, accuracy |
| `visual/` | syntax_pass, precision, recall, f1_score, accuracy |
| `ragas/` | faithfulness, answer_relevancy, answer_correctness, context_recall |
| `eval/` | perplexity_dax, perplexity_mquery, empty_rate, truncated_rate, p_value |
| `hw/` | avg_latency_ms, max_vram_gb, gpu_memory_used_gb, cpu_usage_pct, tokens_per_second |
| `train/` | final_loss, runtime_sec |
| `comparison/` | dax_f1_delta, dax_pass_at_1_delta (post-FT vs baseline) |

## Acceptance Gates (from eval framework doc)

| Metric | Post-FT Target | Gate |
|---|---|---|
| Pass@1 (DAX) | > 72% | HARD |
| Pass@1 (M-Query) | > 68% | HARD |
| CodeBLEU (DAX) | > 0.60 | HARD |
| RAGAS Faithfulness | > 0.92 | HARD |
| Table Hallucination Rate | < 5% | HARD |
| DAX Syntax Pass Rate | > 90% | HARD |
| F1 Score (DAX) | > 0.83 | HARD |
| Empty Output Rate | < 1% | HARD |
| F1 Score (M-Query) | > 0.79 | WARN |
| Visual Type Accuracy | > 75% | WARN |
| Domain Perplexity DAX | < 25 PPL | WARN |

## Azure ML Production Deployment

```bash
# Submit training job
az ml job create --file configs/train_job.yaml \
  --workspace-name your-workspace --resource-group your-rg

# View in Azure ML Studio
# Jobs → [job name] → Metrics / Parameters / Outputs + Logs
```
