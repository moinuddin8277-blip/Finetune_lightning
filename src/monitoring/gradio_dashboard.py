"""
src/monitoring/gradio_dashboard.py
────────────────────────────────────
Gradio dashboard for real-time monitoring on LightningAI and local machines.
Starts automatically in a background thread when the pipeline runs.
Access at: http://localhost:7860  (or public URL if share=True)

8 tabs:
  1. 📊 Training Overview   — live loss curve, hardware, config
  2. 🔷 DAX Evaluation      — syntax, P/R/F1, hallucination
  3. 🔗 M-Query Evaluation  — structure, BLEU, P/R/F1
  4. 🎨 Visual Evaluation   — JSON validity, field binding
  5. 🧠 RAGAS               — faithfulness, relevancy, correctness, recall
  6. 📡 Observability       — latency, VRAM, CPU, empty/truncated rates
  7. 🔍 Prompt Explorer     — responses side-by-side per prompt
  8. ⚙️  Config & Paths       — path guide + full config
"""
from __future__ import annotations

import json, logging, math, os, threading, time
from pathlib import Path

logger = logging.getLogger(__name__)

# ── Shared state updated by training callbacks ──────────────────────────────
_state: dict = {
    "training_active": False, "step": 0, "epoch": 0,
    "loss_history": [], "eval_loss_history": [],
    "tokens_per_sec": 0.0, "gpu_memory_gb": 0.0,
    "cpu_pct": 0.0, "grad_norm": 0.0,
    "config": {}, "results_dir": "outputs/results",
    "start_time": None, "total_steps": 0,
}
_lock = threading.Lock()


def update_state(**kwargs):
    """Called by training loop to push live metrics."""
    with _lock:
        _state.update(kwargs)
        if "loss" in kwargs and "step" in kwargs:
            _state["loss_history"].append((kwargs["step"], kwargs["loss"]))
        if "eval_loss" in kwargs and "step" in kwargs:
            _state["eval_loss_history"].append((kwargs["step"], kwargs["eval_loss"]))


def _sf(v, d=0.0):
    try:
        f = float(v) if v is not None else d
        return d if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return d


def _load_results(results_dir: str) -> dict:
    p = Path(results_dir) / "results_all.json"
    if not p.exists():
        return {}
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return {}


def _load_config(config_path: str) -> dict:
    try:
        import yaml
        with open(config_path) as f:
            return yaml.safe_load(f)
    except Exception:
        return {}


def launch_dashboard(config_path: str = "configs/training_config.yaml",
                     results_dir: str = "outputs/results",
                     port: int = 7860, share: bool = False) -> None:
    try:
        import gradio as gr
    except ImportError:
        logger.error("Gradio not installed: pip install gradio")
        return

    with _lock:
        _state["results_dir"]  = results_dir
        _state["config"]       = _load_config(config_path)
        _state["start_time"]   = time.time()

    def _hw_status():
        with _lock:
            s = dict(_state)
        elapsed = round(time.time() - (s["start_time"] or time.time()))
        h, rem = divmod(elapsed, 3600); m, sec = divmod(rem, 60)
        status = "🟢 TRAINING" if s["training_active"] else "🔵 IDLE"
        return (status, f"Step {s['step']} / {s['total_steps'] or '?'}",
                f"Epoch {s['epoch']}", f"{s['tokens_per_sec']:.0f} tok/s",
                f"{s['gpu_memory_gb']:.1f} GB", f"{s['cpu_pct']:.0f}%",
                f"{s['grad_norm']:.4f}", f"{h:02d}:{m:02d}:{sec:02d}")

    def _loss_plot():
        try:
            import plotly.graph_objects as go
        except ImportError:
            return None
        with _lock:
            train_h = list(_state["loss_history"])
            eval_h  = list(_state["eval_loss_history"])
        fig = go.Figure()
        if train_h:
            steps, losses = zip(*train_h)
            fig.add_trace(go.Scatter(x=list(steps), y=list(losses), mode="lines",
                                     name="Train Loss", line=dict(color="#3B82F6", width=2)))
        if eval_h:
            steps, losses = zip(*eval_h)
            fig.add_trace(go.Scatter(x=list(steps), y=list(losses), mode="lines+markers",
                                     name="Eval Loss", line=dict(color="#10B981", width=2)))
        fig.update_layout(title="Training Loss", xaxis_title="Step", yaxis_title="Loss",
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#FAFAFA"), height=350,
                          legend=dict(bgcolor="rgba(0,0,0,0)"))
        return fig

    def _radar(results: dict):
        try:
            import plotly.graph_objects as go
        except ImportError:
            return None
        cats = ["DAX", "M_QUERY", "Visual", "RAGAS", "DAX"]
        clrs = {"q2k": "#EF4444", "q6k": "#3B82F6", "groq": "#10B981", "grok": "#10B981"}
        lbls = {"q2k": "Baseline", "q6k": "Post-FT", "groq": "Benchmark", "grok": "Benchmark"}
        fig  = go.Figure()
        for mk, data in results.items():
            if mk in ("grok",): continue
            ps = data.get("pillar_scores", {})
            vals = [_sf(ps.get(k, 0)) * 100 for k in ("DAX", "M_QUERY", "Visual", "RAGAS")]
            vals.append(vals[0])
            fig.add_trace(go.Scatterpolar(r=vals, theta=cats, fill="toself",
                                          name=lbls.get(mk, mk),
                                          line=dict(color=clrs.get(mk, "#888"), width=2),
                                          fillcolor=clrs.get(mk, "#888"), opacity=0.3))
        fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                          title="Model Comparison", paper_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#FAFAFA"), height=400)
        return fig

    def refresh():
        results = _load_results(results_dir)
        hw      = _hw_status()
        lp      = _loss_plot()

        def _r(v): return round(_sf(v) * 100, 1)
        def _pct(v): return round(_sf(v), 1)

        dax_rows, mq_rows, vis_rows, ragas_rows, obs_rows = [], [], [], [], []
        for mk, data in results.items():
            if mk in ("grok",): continue
            ps  = data.get("pillar_scores", {})
            clf = data.get("classification", {})
            dc  = clf.get("DAX", {}); mc = clf.get("M_QUERY", {}); vc = clf.get("Visual", {})
            ds  = data.get("dax_sub_scores", {}); ms = data.get("mquery_sub_scores", {})
            vs  = data.get("visual_sub_scores", {}); rs = data.get("ragas_sub_scores", {})
            lbl = data.get("model_label", mk)

            dax_rows.append([lbl, _pct(data.get("overall_pct",0)), _r(ps.get("DAX",0)),
                             _r(ds.get("dax_syntax_pass",0)), round(_sf(ds.get("hallucination_rate",0))*100,1),
                             _r(ds.get("pass_at_1",0)), _r(dc.get("f1_score",0)),
                             _r(dc.get("precision",0)), _r(dc.get("recall",0)), _r(dc.get("accuracy",0))])
            mq_rows.append([lbl, _r(ps.get("M_QUERY",0)), _r(ms.get("mquery_structure_pass",0)),
                            _r(ms.get("pass_at_1",0)), 0, _r(mc.get("f1_score",0)),
                            _r(mc.get("precision",0)), _r(mc.get("recall",0)), _r(mc.get("accuracy",0))])
            vis_rows.append([lbl, _r(ps.get("Visual",0)), _r(vs.get("json_structure_valid",0)),
                             _r(vs.get("has_color_rules",0)), _r(vs.get("has_tooltip_config",0)),
                             _r(vc.get("f1_score",0)), _r(vc.get("precision",0)),
                             _r(vc.get("recall",0)), _r(vc.get("accuracy",0))])
            ragas_rows.append([lbl, _r(ps.get("RAGAS",0)),
                                _r(rs.get("faithfulness",0)), _r(rs.get("answer_relevancy",0)),
                                _r(rs.get("answer_correctness",0)), _r(rs.get("context_recall",0))])

        obs_path = Path(results_dir) / "observability_all.json"
        if obs_path.exists():
            try:
                obs_all = json.loads(obs_path.read_text())
                for mk, obs in obs_all.items():
                    if mk in ("grok",): continue
                    obs_rows.append([obs.get("model_label", mk),
                                     round(_sf(obs.get("avg_latency_ms")), 0),
                                     round(_sf(obs.get("max_vram_gb")), 2),
                                     round(_sf(obs.get("avg_cpu_percent")), 1),
                                     round(_sf(obs.get("empty_rate_pct")), 1),
                                     round(_sf(obs.get("truncated_rate_pct")), 1),
                                     obs.get("total_alerts", 0)])
            except Exception:
                pass

        radar = _radar(results) if results else None
        return (*hw, lp, dax_rows, mq_rows, vis_rows, ragas_rows, radar, obs_rows)

    def load_prompt(pid):
        results = _load_results(results_dir)
        base = bm = pf = ""
        for mk, data in results.items():
            if not isinstance(data, dict): continue
            text = data.get("responses", {}).get(pid, "")
            if isinstance(text, dict): text = json.dumps(text, indent=2)
            lbl = data.get("model_label", mk)
            if "baseline" in lbl.lower() or "q2" in mk.lower(): base = str(text)
            elif "post" in lbl.lower() or "q6" in mk.lower(): pf = str(text)
            elif "groq" in mk.lower() or "grok" in mk.lower(): bm = str(text)
        return base, bm, pf

    # ── Build UI ──────────────────────────────────────────────────────────────
    with gr.Blocks(title="PowerNative Fine-Tuning Dashboard",
                   theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate")) as demo:

        gr.Markdown("# ⚡ PowerNative Fine-Tuning Dashboard\n"
                    "*Qwen2.5-Coder-7B-Instruct · QLoRA · LightningAI*")

        with gr.Tabs():
            with gr.TabItem("📊 Training Overview"):
                with gr.Row():
                    status_b  = gr.Textbox(label="Status",        interactive=False)
                    step_b    = gr.Textbox(label="Steps",          interactive=False)
                    epoch_b   = gr.Textbox(label="Epoch",          interactive=False)
                    tps_b     = gr.Textbox(label="Tokens/sec",     interactive=False)
                    vram_b    = gr.Textbox(label="VRAM (GB)",      interactive=False)
                    cpu_b     = gr.Textbox(label="CPU %",          interactive=False)
                    grad_b    = gr.Textbox(label="Grad Norm",      interactive=False)
                    elapsed_b = gr.Textbox(label="Elapsed",        interactive=False)
                loss_plot = gr.Plot(label="Loss Curves")
                gr.Markdown("### Current Configuration")
                cfg_json  = gr.JSON(label="training_config.yaml", value=_load_config(config_path))

            with gr.TabItem("🔷 DAX Evaluation"):
                dax_tbl = gr.Dataframe(
                    headers=["Model","Overall%","DAX%","Syntax Pass","Hallucination",
                              "Pass@1","F1","P","R","Acc"],
                    label="DAX Metrics", interactive=False)

            with gr.TabItem("🔗 M-Query Evaluation"):
                mq_tbl = gr.Dataframe(
                    headers=["Model","M-Query%","Structure","Pass@1","BLEU","F1","P","R","Acc"],
                    label="M-Query Metrics", interactive=False)

            with gr.TabItem("🎨 Visual Evaluation"):
                vis_tbl = gr.Dataframe(
                    headers=["Model","Visual%","JSON Valid","Color Rules","Tooltip","F1","P","R","Acc"],
                    label="Visual Metrics", interactive=False)

            with gr.TabItem("🧠 RAGAS"):
                ragas_tbl = gr.Dataframe(
                    headers=["Model","RAGAS%","Faithfulness","Relevancy","Correctness","Recall"],
                    label="RAGAS — judged by Groq 120B", interactive=False)
                radar_plt = gr.Plot(label="Model Comparison Radar")

            with gr.TabItem("📡 Observability"):
                obs_tbl = gr.Dataframe(
                    headers=["Model","Avg Latency(ms)","Max VRAM","Avg CPU%","Empty%","Truncated%","Alerts"],
                    label="Hardware & Quality Observability", interactive=False)

            with gr.TabItem("🔍 Prompt Explorer"):
                prompt_sel = gr.Dropdown(
                    choices=[f"P0{i}" for i in range(1, 10)] + ["P10"],
                    label="Select Prompt", value="P01")
                with gr.Row():
                    base_txt = gr.Textbox(label="Baseline Response",  lines=12, interactive=False)
                    bm_txt   = gr.Textbox(label="Benchmark Response", lines=12, interactive=False)
                    pf_txt   = gr.Textbox(label="Post-FT Response",   lines=12, interactive=False)

            with gr.TabItem("⚙️ Config & Paths"):
                gr.Markdown("""
### Path Configuration — Edit `configs/training_config.yaml`

| Setting | YAML key | Example |
|---------|----------|---------|
| PBI dataset (cloned) | `data.local_paths.pbi_dataset_dir` | `/teamspace/.../pipeline_output` |
| Schemas JSONL | `data.local_paths.schemas_jsonl_dir` | `/teamspace/.../Schemas/schemas` |
| Schema PDFs | `data.local_paths.schema_pdfs_dir` | `/teamspace/.../Schemas/Schema_pdfs` |
| Qwen model (local) | `model.local_model_path` | `/teamspace/.../models/qwen2.5-coder-7b-instruct` |
| Baseline Q8_0 GGUF | `evaluation.baseline_model_paths.q8_0` | `/teamspace/.../qwen2.5-coder-7b-instruct-q8_0.gguf` |
| Baseline Q2_K GGUF | `evaluation.baseline_model_paths.q2_k` | `/teamspace/.../qwen2.5-coder-7b-instruct-q2_k.gguf` |
| Data mode | `data.mode` | `"local"` or `"github"` |
| Model source | `model.source` | `"local"`, `"huggingface"`, or `"azure_blob"` |
| Baseline model | `evaluation.baseline_model` | `"q8_0"` or `"q2_k"` |
| Benchmark model | `evaluation.benchmark_model` | `"groq_120b"` or `"claude_sonnet"` |
""")
                full_cfg = gr.JSON(label="Full Config", value=_load_config(config_path))

        refresh_btn = gr.Button("🔄 Refresh Now", variant="secondary")
        all_outputs = [status_b, step_b, epoch_b, tps_b, vram_b, cpu_b, grad_b, elapsed_b,
                       loss_plot, dax_tbl, mq_tbl, vis_tbl, ragas_tbl, radar_plt, obs_tbl]

        refresh_btn.click(fn=refresh, outputs=all_outputs)
        prompt_sel.change(fn=load_prompt, inputs=[prompt_sel],
                          outputs=[base_txt, bm_txt, pf_txt])
        demo.load(fn=refresh, outputs=all_outputs)

    logger.info("Gradio dashboard launching on port %d (share=%s)", port, share)
    demo.launch(server_port=port, share=share, quiet=True, prevent_thread_lock=True)


def launch_in_background(config_path: str = "configs/training_config.yaml",
                          results_dir: str = "outputs/results",
                          port: int = 7860, share: bool = False) -> threading.Thread:
    """Launch Gradio in a background thread — pipeline continues unblocked."""
    t = threading.Thread(
        target=launch_dashboard,
        kwargs=dict(config_path=config_path, results_dir=results_dir,
                    port=port, share=share),
        daemon=True, name="gradio_dashboard")
    t.start()
    logger.info("Gradio dashboard → http://localhost:%d", port)
    return t
