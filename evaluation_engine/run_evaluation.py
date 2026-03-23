# =============================================================================
# run_evaluation.py — PowerBI Model Evaluation Framework
# Main orchestrator — runs all prompts, scores across 4 pillars, saves outputs
#
# FIXES applied:
#   FIX-1  Now imports from prompts_v2 (no schema hints in prompts, model must
#          generate its own JSON structure). Change back to "from prompts import"
#          if you want schema-guided prompts (v1 behaviour).
#   FIX-2  Visual JSON responses (P08, P09) are saved as parsed JSON objects
#          in results_{model}.json rather than raw strings, so the dashboard
#          can render them properly with json.dumps(indent=2).
#   FIX-3  update_combined_json now also creates an alias entry under "groq"
#          when model key is "grok" (and vice-versa) so that dashboard's
#          load_detail() always finds the right file regardless of which key
#          the older results_all.json was written with.
# =============================================================================

import os
import json
import csv
import math
import time
from datetime import datetime

from config import (
    ACTIVE_MODEL,
    MODEL_LABELS,
    RESULTS_DIR,
    RESULTS_JSON,
    RESULTS_CSV,
    COMBINED_JSON,
    LLAMA_SERVER_COMMANDS,
)

# FIX-1: Use prompts_v2 (no schema hints — cleaner benchmark)
# To revert to structured prompts, change to: from prompts import get_all_prompts
from prompts_v2      import get_all_prompts
from model_runner    import run_all_prompts, check_server_health
from scorer          import score_result, aggregate_scores
from ragas_evaluator import run_ragas_on_results


# =============================================================================
# HELPERS
# =============================================================================

def safe_float(v, default=0.0) -> float:
    try:
        f = float(v) if v is not None else default
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def safe_pct(v, default=0.0) -> float:
    return round(safe_float(v, default), 1)


def clean_json(obj):
    """Recursively convert NaN/Inf floats to None for JSON serialisation."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):  return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):  return [clean_json(i) for i in obj]
    return obj


def setup_results_dir():
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
        print(f"  Created folder: {RESULTS_DIR}/")


def _clf(scored_result, pillar_key, metric):
    return safe_float(
        scored_result.get(f"{pillar_key}_scores", {})
                     .get("classification", {})
                     .get(metric, 0)
    )


# =============================================================================
# EXTRACT VISUAL JSON — FIX-2
# =============================================================================

def _extract_visual_json(scored_result: dict):
    """
    For Visual JSON prompts (P08, P09): return the parsed JSON object so
    results_{model}.json stores the actual visual schema structure rather than
    a raw string. Falls back to the raw string if parsing fails.
    """
    vs     = scored_result.get("visual_scores", {})
    parsed = vs.get("parsed_visual_json")   # set by score_visual_response()
    if parsed is not None:
        return parsed

    raw   = scored_result.get("response_text", "")
    clean = raw.strip()
    if clean.startswith("```"):
        lines = clean.split("\n")
        clean = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        return json.loads(clean)
    except Exception:
        import re
        m = re.search(r'\{.*\}', clean, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
    return raw   # last resort: keep as string


VISUAL_PROMPT_IDS = {"P08", "P09"}


# =============================================================================
# OBSERVABILITY SUMMARY
# =============================================================================

def build_observability_summary(model_results: list, scored_results: list = None) -> dict:
    n = len(model_results)
    if n == 0:
        return {}

    clf_map = {}
    if scored_results:
        for r in scored_results:
            pid = r.get("prompt_id", "")
            clf_map[pid] = {
                "dax_precision"        : _clf(r, "dax",    "precision"),
                "dax_recall"           : _clf(r, "dax",    "recall"),
                "dax_f1"               : _clf(r, "dax",    "f1_score"),
                "dax_accuracy"         : _clf(r, "dax",    "accuracy"),
                "mquery_precision"     : _clf(r, "mquery", "precision"),
                "mquery_recall"        : _clf(r, "mquery", "recall"),
                "mquery_f1"            : _clf(r, "mquery", "f1_score"),
                "mquery_accuracy"      : _clf(r, "mquery", "accuracy"),
                "visual_precision"     : _clf(r, "visual", "precision"),
                "visual_recall"        : _clf(r, "visual", "recall"),
                "visual_f1"            : _clf(r, "visual", "f1_score"),
                "visual_accuracy"      : _clf(r, "visual", "accuracy"),
                "overall_pct"          : safe_float(r.get("overall_pct")),
                "dax_pct"              : safe_float(r.get("dax_scores",    {}).get("pillar_score_pct")),
                "mquery_pct"           : safe_float(r.get("mquery_scores", {}).get("pillar_score_pct")),
                "visual_pct"           : safe_float(r.get("visual_scores", {}).get("pillar_score_pct")),
                "ragas_pct"            : safe_float(r.get("ragas_scores",  {}).get("pillar_score_pct")),
            }

    per_sample = []
    for r in model_results:
        pid      = r.get("prompt_id", "")
        clf_data = clf_map.get(pid, {})
        sample   = {
            "prompt_id"    : pid,
            "prompt_title" : r.get("prompt_title", ""),
            "latency_ms"   : r.get("latency_ms", 0),
            "vram_gb"      : r.get("vram_gb"),
            "gpu_watts"    : r.get("gpu_watts"),
            "cpu_percent"  : r.get("cpu_percent"),
            "output_tokens": r.get("output_tokens", 0),
            "prompt_tokens": r.get("prompt_tokens", 0),
            "is_empty"     : r.get("is_empty", False),
            "is_truncated" : r.get("is_truncated", False),
            "success"      : r.get("success", False),
            "alerts"       : r.get("alerts", []),
        }
        sample.update(clf_data)
        per_sample.append(sample)

    latencies = [s["latency_ms"]    for s in per_sample]
    vrams     = [s["vram_gb"]       for s in per_sample if s["vram_gb"]     is not None]
    watts     = [s["gpu_watts"]     for s in per_sample if s["gpu_watts"]   is not None]
    cpus      = [s["cpu_percent"]   for s in per_sample if s["cpu_percent"] is not None]
    out_toks  = [s["output_tokens"] for s in per_sample]

    empty_count     = sum(1 for s in per_sample if s["is_empty"])
    truncated_count = sum(1 for s in per_sample if s["is_truncated"])
    all_alerts      = [a for s in per_sample for a in s["alerts"]]
    vram_alerts     = [s for s in per_sample if s["vram_gb"]    and s["vram_gb"]   > 7.5]
    latency_alerts  = [s for s in per_sample if s["latency_ms"] > 5000]
    cpu_alerts      = [s for s in per_sample if s["cpu_percent"] and s["cpu_percent"] > 90]

    def avg_clf(key):
        vals = [safe_float(s.get(key)) for s in per_sample if s.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else 0.0

    return {
        "model"       : model_results[0].get("model", ACTIVE_MODEL),
        "model_label" : model_results[0].get("model_label", MODEL_LABELS.get(ACTIVE_MODEL, ACTIVE_MODEL)),
        "total_samples": n,
        "avg_latency_ms"    : round(sum(latencies) / n, 1),
        "max_latency_ms"    : max(latencies),
        "min_latency_ms"    : min(latencies),
        "avg_vram_gb"       : round(sum(vrams) / len(vrams), 2) if vrams else None,
        "max_vram_gb"       : max(vrams) if vrams else None,
        "avg_gpu_watts"     : round(sum(watts) / len(watts), 1) if watts else None,
        "max_gpu_watts"     : max(watts) if watts else None,
        "avg_cpu_percent"   : round(sum(cpus) / len(cpus), 1)   if cpus  else None,
        "max_cpu_percent"   : max(cpus) if cpus else None,
        "avg_output_tokens" : round(sum(out_toks) / n, 1),
        "empty_count"       : empty_count,
        "empty_rate_pct"    : round(empty_count     / n * 100, 1),
        "truncated_count"   : truncated_count,
        "truncated_rate_pct": round(truncated_count / n * 100, 1),
        "total_alerts"       : len(all_alerts),
        "vram_alert_count"   : len(vram_alerts),
        "latency_alert_count": len(latency_alerts),
        "cpu_alert_count"    : len(cpu_alerts),
        "alert_list"         : all_alerts,
        "avg_classification": {
            "DAX"    : {"precision": avg_clf("dax_precision"),
                        "recall"   : avg_clf("dax_recall"),
                        "f1_score" : avg_clf("dax_f1"),
                        "accuracy" : avg_clf("dax_accuracy")},
            "M_QUERY": {"precision": avg_clf("mquery_precision"),
                        "recall"   : avg_clf("mquery_recall"),
                        "f1_score" : avg_clf("mquery_f1"),
                        "accuracy" : avg_clf("mquery_accuracy")},
            "Visual" : {"precision": avg_clf("visual_precision"),
                        "recall"   : avg_clf("visual_recall"),
                        "f1_score" : avg_clf("visual_f1"),
                        "accuracy" : avg_clf("visual_accuracy")},
        },
        "per_sample": per_sample,
    }


# =============================================================================
# SAVE FUNCTIONS
# =============================================================================

def save_results_json(data: dict, filepath: str):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(clean_json(data), f, indent=2, ensure_ascii=False)
    print(f"  Saved → {filepath}")


def save_results_csv(scored_results: list, filepath: str):
    if not scored_results:
        return
    rows = []
    for r in scored_results:
        dc = r.get("dax_scores",    {}).get("classification", {})
        mc = r.get("mquery_scores", {}).get("classification", {})
        vc = r.get("visual_scores", {}).get("classification", {})
        rows.append({
            "model"              : r.get("model_label", ""),
            "prompt_id"          : r.get("prompt_id", ""),
            "prompt_title"       : r.get("prompt_title", ""),
            "category"           : r.get("prompt_category", ""),
            "pillar"             : r.get("prompt_pillar", ""),
            "overall_pct"        : safe_pct(r.get("overall_pct")),
            "dax_pct"            : safe_pct(r["dax_scores"].get("pillar_score_pct")),
            "mquery_pct"         : safe_pct(r["mquery_scores"].get("pillar_score_pct")),
            "visual_pct"         : safe_pct(r["visual_scores"].get("pillar_score_pct")),
            "ragas_pct"          : safe_pct(r["ragas_scores"].get("pillar_score_pct")),
            "faithfulness"       : safe_float(r["ragas_scores"]["sub_scores"].get("faithfulness")),
            "answer_relevancy"   : safe_float(r["ragas_scores"]["sub_scores"].get("answer_relevancy")),
            "answer_correctness" : safe_float(r["ragas_scores"]["sub_scores"].get("answer_correctness")),
            "context_recall"     : safe_float(r["ragas_scores"]["sub_scores"].get("context_recall")),
            "dax_syntax_pass"    : safe_float(r["dax_scores"]["sub_scores"].get("dax_syntax_pass")),
            "hallucination_rate" : safe_float(r["dax_scores"]["sub_scores"].get("hallucination_rate")),
            "pass_at_1"          : safe_float(r["dax_scores"]["sub_scores"].get("pass_at_1")),
            "fn_correctness"     : safe_float(r["dax_scores"]["sub_scores"].get("function_correctness")),
            "mquery_structure"   : safe_float(r["mquery_scores"]["sub_scores"].get("mquery_structure_pass")),
            "source_step"        : safe_float(r["mquery_scores"]["sub_scores"].get("source_step_present")),
            "error_handling"     : safe_float(r["mquery_scores"]["sub_scores"].get("error_handling_present")),
            "step_completeness"  : safe_float(r["mquery_scores"]["sub_scores"].get("step_completeness")),
            "dax_precision"      : safe_float(dc.get("precision")),
            "dax_recall"         : safe_float(dc.get("recall")),
            "dax_f1"             : safe_float(dc.get("f1_score")),
            "dax_accuracy"       : safe_float(dc.get("accuracy")),
            "mquery_precision"   : safe_float(mc.get("precision")),
            "mquery_recall"      : safe_float(mc.get("recall")),
            "mquery_f1"          : safe_float(mc.get("f1_score")),
            "mquery_accuracy"    : safe_float(mc.get("accuracy")),
            "visual_precision"   : safe_float(vc.get("precision")),
            "visual_recall"      : safe_float(vc.get("recall")),
            "visual_f1"          : safe_float(vc.get("f1_score")),
            "visual_accuracy"    : safe_float(vc.get("accuracy")),
            "latency_ms"         : r.get("latency_ms", 0),
            "vram_gb"            : r.get("vram_gb", ""),
            "gpu_watts"          : r.get("gpu_watts", ""),
            "cpu_percent"        : r.get("cpu_percent", ""),
            "prompt_tokens"      : r.get("prompt_tokens", 0),
            "output_tokens"      : r.get("output_tokens", 0),
            "is_empty"           : r.get("is_empty", False),
            "is_truncated"       : r.get("is_truncated", False),
            "ragas_method"       : r["ragas_scores"].get("ragas_method", ""),
            "success"            : r.get("success", False),
            "error"              : r.get("error", ""),
        })
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved → {filepath}")


def update_combined_json(new_summary: dict):
    """
    Merge this model's summary into results_all.json.
    FIX-3: Write under ACTIVE_MODEL key AND also under the grok/groq alias
           so that dashboard's load_detail() finds the right file no matter
           which key an older results_all.json was written with.
    """
    combined = {}
    if os.path.exists(COMBINED_JSON):
        with open(COMBINED_JSON, "r", encoding="utf-8") as f:
            try:    combined = json.load(f)
            except: combined = {}

    key = new_summary.get("model") or ACTIVE_MODEL
    combined[key] = new_summary

    # FIX-3: cross-write alias so "grok" and "groq" both resolve
    _ALIAS = {"groq": "grok", "grok": "groq"}
    if key in _ALIAS:
        combined[_ALIAS[key]] = new_summary

    with open(COMBINED_JSON, "w", encoding="utf-8") as f:
        json.dump(clean_json(combined), f, indent=2, ensure_ascii=False)
    print(f"  Updated → {COMBINED_JSON}  (models: {list(combined.keys())})")


def save_observability_json(obs_summary: dict):
    filepath = f"{RESULTS_DIR}/observability_{ACTIVE_MODEL}.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(clean_json(obs_summary), f, indent=2, ensure_ascii=False)
    print(f"  Saved → {filepath}")

    combined_obs_path = f"{RESULTS_DIR}/observability_all.json"
    combined_obs = {}
    if os.path.exists(combined_obs_path):
        with open(combined_obs_path, "r") as f:
            try:    combined_obs = json.load(f)
            except: combined_obs = {}

    model_key = obs_summary.get("model", ACTIVE_MODEL)
    combined_obs[model_key] = obs_summary
    # FIX-3: alias for observability too
    _ALIAS = {"groq": "grok", "grok": "groq"}
    if model_key in _ALIAS:
        combined_obs[_ALIAS[model_key]] = obs_summary

    with open(combined_obs_path, "w", encoding="utf-8") as f:
        json.dump(clean_json(combined_obs), f, indent=2, ensure_ascii=False)
    print(f"  Updated → {combined_obs_path}")


# =============================================================================
# PRINT SUMMARY
# =============================================================================

def print_summary(summary: dict):
    print("\n" + "=" * 70)
    print(f"RESULTS SUMMARY — {summary.get('model_label', '')}")
    print("=" * 70)
    print(f"  Overall Score  : {safe_pct(summary.get('overall_pct'))}%")
    ps = summary.get("pillar_scores", {})
    print(f"  DAX Pillar     : {safe_pct(ps.get('DAX',0)*100)}%")
    print(f"  M-Query Pillar : {safe_pct(ps.get('M_QUERY',0)*100)}%")
    print(f"  Visual Pillar  : {safe_pct(ps.get('Visual',0)*100)}%")
    print(f"  RAGAS Pillar   : {safe_pct(ps.get('RAGAS',0)*100)}%")
    print(f"  Avg Latency    : {summary.get('avg_latency_ms', 0):.0f}ms")

    print("\n  RAGAS Sub-scores:")
    for k, v in summary.get("ragas_sub_scores", {}).items():
        sv = safe_float(v)
        print(f"    {k:<24} {sv:.3f}  {'█' * int(sv * 20)}")

    print("\n  DAX Sub-scores:")
    for k, v in summary.get("dax_sub_scores", {}).items():
        sv = safe_float(v)
        print(f"    {k:<24} {sv:.3f}  {'█' * int(sv * 20)}")

    print("\n  M-Query Sub-scores:")
    for k, v in summary.get("mquery_sub_scores", {}).items():
        sv = safe_float(v)
        print(f"    {k:<24} {sv:.3f}  {'█' * int(sv * 20)}")

    print("\n  Classification — Precision / Recall / F1 / Accuracy:")
    clf = summary.get("classification", {})
    for pillar, metrics in clf.items():
        p  = safe_float(metrics.get("precision"))
        r  = safe_float(metrics.get("recall"))
        f1 = safe_float(metrics.get("f1_score"))
        ac = safe_float(metrics.get("accuracy"))
        print(f"    {pillar:<10} P:{p:.3f}  R:{r:.3f}  F1:{f1:.3f}  Acc:{ac:.3f}")

    print("\n  Per-Prompt Breakdown:")
    print(f"  {'ID':<5} {'Title':<30} {'Ovr':>6} {'DAX':>6} {'M-Q':>6} {'Vis':>6} {'RGS':>6}")
    print(f"  {'-'*5} {'-'*30} {'-'*6} {'-'*6} {'-'*6} {'-'*6} {'-'*6}")
    for pp in summary.get("per_prompt", []):
        o  = safe_pct(pp.get("overall_pct"))
        d  = f"{safe_pct(pp.get('dax_pct'))}"    if pp.get("dax_pct")    is not None else "N/A"
        mq = f"{safe_pct(pp.get('mquery_pct'))}" if pp.get("mquery_pct") is not None else "N/A"
        v  = f"{safe_pct(pp.get('visual_pct'))}" if pp.get("visual_pct") is not None else "N/A"
        r  = f"{safe_pct(pp.get('ragas_pct'))}"  if pp.get("ragas_pct")  is not None else "N/A"
        print(f"  {pp['prompt_id']:<5} {pp['prompt_title'][:29]:<30} "
              f"{o:>5.1f}% {d:>5}% {mq:>5}% {v:>5}% {r:>5}%")
    print("=" * 70)


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def run_evaluation(skip_ragas: bool = False):
    run_start = time.time()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print("\n" + "=" * 60)
    print("POWERBI MODEL EVALUATION FRAMEWORK")
    print("=" * 60)
    print(f"  Active Model : {MODEL_LABELS.get(ACTIVE_MODEL, ACTIVE_MODEL)}")
    print(f"  Timestamp    : {timestamp}")
    print(f"  Prompt Set   : v2 (no schema hints)")
    print(f"  RAGAS Judge  : {'ENABLED (Direct GROQ)' if not skip_ragas else 'SKIPPED (fallback)'}")
    print("=" * 60)

    setup_results_dir()

    # 1. Load prompts (v2)
    prompts     = get_all_prompts()
    prompts_map = {p["id"]: p for p in prompts}
    print(f"\nLoaded {len(prompts)} prompts (v2 — no schema hints)")

    # 2. Server health check
    print("\nChecking model server...")
    server_ok = check_server_health(ACTIVE_MODEL)
    if not server_ok:
        print("\n" + "!" * 60)
        print("SERVER NOT RUNNING — Cannot proceed")
        if ACTIVE_MODEL in LLAMA_SERVER_COMMANDS:
            print(f"\nStart with:\n{LLAMA_SERVER_COMMANDS[ACTIVE_MODEL]}")
        return

    # 3. Run all prompts
    model_results = run_all_prompts(prompts)
    if not model_results:
        print("\n[ERROR] No results returned. Aborting.")
        return

    # 4. RAGAS scoring
    if skip_ragas:
        print("\nSkipping RAGAS (--skip-ragas flag)")
        ragas_scores_map = {}
    else:
        ragas_scores_map = run_ragas_on_results(model_results, prompts_map)

    # 5. Score all results across 4 pillars
    print("\nScoring responses across 4 pillars (DAX / M-Query / Visual / RAGAS)...")
    scored_results = []
    for result in model_results:
        prompt_id    = result.get("prompt_id")
        prompt       = prompts_map.get(prompt_id, {})
        ragas_scores = ragas_scores_map.get(prompt_id, None)

        scored = score_result(
            model_result=result,
            prompt=prompt,
            ragas_scores=ragas_scores,
        )
        scored_results.append(scored)

        o  = safe_pct(scored.get("overall_pct"))
        d  = scored["dax_scores"].get("pillar_score_pct")
        mq = scored["mquery_scores"].get("pillar_score_pct")
        v  = scored["visual_scores"].get("pillar_score_pct")
        r  = safe_pct(scored["ragas_scores"].get("pillar_score_pct"))
        d_str  = f"{safe_pct(d)}%"  if d  is not None else "N/A"
        mq_str = f"{safe_pct(mq)}%" if mq is not None else "N/A"
        v_str  = f"{safe_pct(v)}%"  if v  is not None else "N/A"
        print(f"  [{prompt_id}] Overall:{o}%  DAX:{d_str}  M-Q:{mq_str}  Visual:{v_str}  RAGAS:{r}%")

    # 6. Build observability summary
    print("\nBuilding observability summary...")
    obs_summary = build_observability_summary(model_results, scored_results)

    # 7. Aggregate all scores
    summary = aggregate_scores(scored_results)
    summary["timestamp"]   = timestamp
    summary["skip_ragas"]  = skip_ragas
    summary["run_time_s"]  = round(time.time() - run_start, 1)
    summary["prompt_set"]  = "v2"

    # 8. Print summary
    print_summary(summary)

    # 9. Save all outputs — FIX-2: Visual JSON responses saved as objects
    print("\nSaving results...")
    full_output = {
        "summary"       : summary,
        "scored_results": [
            {k: v for k, v in r.items() if k != "prompt"}
            for r in scored_results
        ],
        "responses": {
            r["prompt_id"]: (
                _extract_visual_json(r)
                if r.get("prompt_id") in VISUAL_PROMPT_IDS
                else r.get("response_text", "")
            )
            for r in scored_results
        },
    }
    save_results_json(full_output, RESULTS_JSON)
    save_results_csv(scored_results, RESULTS_CSV)
    update_combined_json(summary)
    save_observability_json(obs_summary)

    # 10. Done
    total = round(time.time() - run_start, 1)
    print(f"\n{'='*60}")
    print(f"EVALUATION COMPLETE in {total}s")
    print(f"  Results      : {RESULTS_JSON}")
    print(f"  CSV          : {RESULTS_CSV}")
    print(f"  Combined     : {COMBINED_JSON}")
    print(f"  Observability: {RESULTS_DIR}/observability_{ACTIVE_MODEL}.json")

    models_done = []
    if os.path.exists(COMBINED_JSON):
        with open(COMBINED_JSON, "r") as f:
            try:    models_done = list(json.load(f).keys())
            except: pass

    remaining = [m for m in ["q2k", "q6k", "groq"] if m not in models_done]
    if remaining:
        print(f"\n  → Still need to run : {remaining}")
        print(f"  → Change ACTIVE_MODEL in config.py and run again")
    else:
        print(f"\n  → All 3 models done!")
        print(f"  → Launch: streamlit run dashboard.py")
    print("=" * 60 + "\n")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import sys
    skip_ragas = "--skip-ragas" in sys.argv
    run_evaluation(skip_ragas=skip_ragas)
