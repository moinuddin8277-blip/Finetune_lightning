# =============================================================================
# scorer.py — PowerBI Model Evaluation Framework
# Scores responses across 4 pillars:
#   DAX     → syntax, functions, hallucination + Precision/Recall/F1/Accuracy
#   M_QUERY → structure, steps, functions      + Precision/Recall/F1/Accuracy
#   Visual  → JSON, fields, formatting         + Precision/Recall/F1/Accuracy
#   RAGAS   → faithfulness, relevancy, correctness, recall
#
# FIXES applied:
#   FIX-1  _zero_mquery: "score if score else None" returned None for score=0
#          which made M_QUERY prompts with empty responses indistinguishable
#          from non-applicable prompts (both showed None). Fixed to "score".
#   FIX-2  compute_mquery_pillar: score_mquery_response(text) → (text, prompt)
#          Without the prompt, expected_keywords/mquery_functions were never
#          checked, so pass_at_1 and function_correctness defaulted to 0.5.
#   FIX-3  compute_visual_pillar: score_visual_response(text) → (text, prompt)
#          Same issue — visual_type_accuracy / field_binding based on keywords
#          in the prompt were ignored, locking visual sub-scores to 0.5.
# =============================================================================

import re
import math
from typing import Optional

from config import RUBRIC_WEIGHTS, RAGAS_METRICS
from dax_parser import (
    score_dax_response,
    score_mquery_response,
    score_visual_response,
    extract_dax_functions,
    extract_mquery_functions,
    extract_mquery_steps,
)


# =============================================================================
# CLASSIFICATION METRICS — Precision / Recall / F1 / Accuracy
# =============================================================================

def compute_prf1a(predicted: set, ground_truth: set, universe: set = None) -> dict:
    """
    Compute Precision, Recall, F1, Accuracy using set-based token matching.

    predicted    : tokens/functions the model generated
    ground_truth : tokens/functions expected (from prompt definition)
    universe     : all possible items — needed for TN in Accuracy
                   defaults to predicted ∪ ground_truth if None
    """
    predicted    = {str(k).upper() for k in predicted}
    ground_truth = {str(k).upper() for k in ground_truth}
    universe     = {str(k).upper() for k in (universe or (predicted | ground_truth))}

    tp = len(predicted & ground_truth)
    fp = len(predicted - ground_truth)
    fn = len(ground_truth - predicted)
    tn = len(universe - predicted - ground_truth)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    accuracy  = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

    return {
        "precision": round(precision, 3),
        "recall"   : round(recall,    3),
        "f1_score" : round(f1,        3),
        "accuracy" : round(accuracy,  3),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def _zero_clf():
    return {"precision":0.0,"recall":0.0,"f1_score":0.0,"accuracy":0.0,
            "tp":0,"fp":0,"fn":0,"tn":0}


def _kw_tokens(text: str) -> set:
    """Extract UPPER-CASE identifiers from response text."""
    return {m.group(1) for m in re.finditer(r'\b([A-Z][A-Z0-9_.]{1,})\b', text.upper())}


# =============================================================================
# SAFE FLOAT
# =============================================================================

def _sf(v, d=0.0):
    try:
        f = float(v) if v is not None else d
        return d if (math.isnan(f) or math.isinf(f)) else f
    except: return d


# =============================================================================
# DAX PILLAR
# =============================================================================

def compute_dax_pillar(result: dict, prompt: dict) -> dict:
    """
    Only score DAX for DAX/END_TO_END category prompts.
    Returns pillar_score_pct=None for non-DAX prompts so they show N/A.
    """
    category = prompt.get("category", "")

    if category not in ("DAX", "END_TO_END"):
        return {"pillar_score_pct": None,
                "sub_scores": {"dax_syntax_pass":0,"hallucination_rate":0,
                               "function_correctness":0,"pass_at_1":0},
                "classification": _zero_clf(), "rubric_breakdown": {}}

    text = result.get("response_text", "")
    if not text or not text.strip():
        return {"pillar_score_pct": 0,
                "sub_scores": {"dax_syntax_pass":0,"hallucination_rate":0,
                               "function_correctness":0,"pass_at_1":0},
                "classification": _zero_clf(), "rubric_breakdown": {}}

    dax_raw = score_dax_response(text, prompt)

    gt_fns  = set(prompt.get("dax_functions",    []))
    gt_kws  = set(prompt.get("expected_keywords", []))
    gt      = gt_fns | gt_kws

    pred_fns = extract_dax_functions(text)
    pred_kws = _kw_tokens(text) & gt
    pred     = pred_fns | pred_kws

    prf1a = compute_prf1a(pred, gt)

    s = dax_raw.get("dax_syntax_pass",     0)
    h = dax_raw.get("hallucination_rate",   0)
    f = dax_raw.get("function_correctness", 0)
    p = dax_raw.get("pass_at_1",            0)

    rubric = (
        RUBRIC_WEIGHTS["syntactic_correctness"] * s +
        RUBRIC_WEIGHTS["runs_without_error"]    * (1 - h) +
        RUBRIC_WEIGHTS["best_practices"]        * f +
        RUBRIC_WEIGHTS["handles_edge_cases"]    * p
    )

    return {
        "pillar_score_pct": round(rubric * 100, 1),
        "sub_scores": {
            "dax_syntax_pass"     : round(s, 3),
            "hallucination_rate"  : round(h, 3),
            "function_correctness": round(f, 3),
            "pass_at_1"           : round(p, 3),
        },
        "classification"  : prf1a,
        "rubric_breakdown": dax_raw.get("rubric_breakdown", {}),
    }


# =============================================================================
# M-QUERY PILLAR
# =============================================================================

def _zero_mquery(score=0):
    # FIX-1: "score if score else None" returned None when score=0
    #         (0 is falsy in Python). Use plain assignment so 0 stays 0
    #         and None stays None — both are valid distinct states.
    return {
        "pillar_score_pct": score,      # ← FIX-1: was "score if score else None"
        "sub_scores": {"mquery_structure_pass":0,"source_step_present":0,
                       "error_handling_present":0,"step_completeness":0},
        "classification": _zero_clf(),
        "rubric_breakdown": {},
    }


def compute_mquery_pillar(result: dict, prompt: dict) -> dict:
    """
    Only score M-Query for M_QUERY category prompts.
    Returns pillar_score_pct=None for non-M-Query prompts so they show N/A.
    """
    category = prompt.get("category", "")

    if category not in ("M_QUERY", "END_TO_END"):
        return _zero_mquery(None)

    text = result.get("response_text", "")
    if not text or not text.strip():
        return _zero_mquery(0)

    # FIX-2: pass prompt so expected_keywords / mquery_functions are checked
    mq_raw = score_mquery_response(text, prompt)

    gt_fns   = set(prompt.get("mquery_functions", []))
    gt_steps = set(prompt.get("mquery_steps",     []))
    gt_kws   = set(prompt.get("expected_keywords", []))
    gt       = gt_fns | gt_steps | gt_kws

    pred_fns   = extract_mquery_functions(text)
    pred_steps = set(extract_mquery_steps(text))
    pred_kws   = _kw_tokens(text) & gt
    pred       = pred_fns | pred_steps | pred_kws

    prf1a = compute_prf1a(pred, gt)

    s = mq_raw.get("mquery_structure_pass",   0)
    r = mq_raw.get("source_step_present",      0)
    e = mq_raw.get("error_handling_present",   0)
    c = mq_raw.get("step_completeness",        0)

    rubric = (
        RUBRIC_WEIGHTS["syntactic_correctness"] * s +
        RUBRIC_WEIGHTS["runs_without_error"]    * r +
        RUBRIC_WEIGHTS["best_practices"]        * e +
        RUBRIC_WEIGHTS["handles_edge_cases"]    * c
    )

    return {
        "pillar_score_pct": round(rubric * 100, 1),
        "sub_scores": {
            "mquery_structure_pass" : round(s, 3),
            "source_step_present"   : round(r, 3),
            "error_handling_present": round(e, 3),
            "step_completeness"     : round(c, 3),
        },
        "classification"  : prf1a,
        "rubric_breakdown": mq_raw.get("rubric_breakdown", {}),
    }


# =============================================================================
# VISUAL PILLAR
# =============================================================================

def compute_visual_pillar(result: dict, prompt: dict) -> dict:
    """
    Only score Visual for VISUAL_JSON/END_TO_END category prompts.
    Returns pillar_score_pct=None for non-Visual prompts so they show N/A.
    """
    category = prompt.get("category", "")

    if category not in ("VISUAL_JSON", "END_TO_END"):
        return {"pillar_score_pct": None,
                "sub_scores": {"visual_type_accuracy":0,"field_binding_correct":0},
                "classification": _zero_clf(), "rubric_breakdown": {}}

    text = result.get("response_text", "")
    if not text or not text.strip():
        return {"pillar_score_pct": 0,
                "sub_scores": {"visual_type_accuracy":0,"field_binding_correct":0},
                "classification": _zero_clf(), "rubric_breakdown": {}}

    # FIX-3: pass prompt so visual_type_accuracy / field_binding_correct
    #        are evaluated against actual expected_keywords and context
    vis_raw = score_visual_response(text, prompt)

    gt   = set(prompt.get("expected_keywords", []))
    pred = _kw_tokens(text) & gt

    prf1a = compute_prf1a(pred, gt)

    t = vis_raw.get("visual_type_accuracy",  0)
    b = vis_raw.get("field_binding_correct",  0)

    rubric = (
        RUBRIC_WEIGHTS["syntactic_correctness"] * t +
        RUBRIC_WEIGHTS["runs_without_error"]    * b +
        RUBRIC_WEIGHTS["best_practices"]        * t +
        RUBRIC_WEIGHTS["handles_edge_cases"]    * b
    ) / 2

    return {
        "pillar_score_pct": round(rubric * 100, 1),
        "sub_scores": {
            "visual_type_accuracy" : round(t, 3),
            "field_binding_correct": round(b, 3),
            # Pass through any extra sub-scores from score_visual_response
            **{k: round(_sf(v), 3) for k, v in vis_raw.items()
               if k not in ("visual_type_accuracy","field_binding_correct",
                            "rubric_breakdown","parsed_visual_json")
               and isinstance(v, (int, float))}
        },
        "classification"  : prf1a,
        "rubric_breakdown": vis_raw.get("rubric_breakdown", {}),
        # Store parsed JSON for dashboard display
        "parsed_visual_json": vis_raw.get("parsed_visual_json"),
    }


# =============================================================================
# RAGAS PILLAR
# =============================================================================

def compute_ragas_pillar(ragas_scores: Optional[dict]) -> dict:
    if not ragas_scores:
        return {"pillar_score_pct":0,"sub_scores":{m:0 for m in RAGAS_METRICS},
                "ragas_method":"fallback","rubric_breakdown":{}}

    sub     = {m: _sf(ragas_scores.get(m, 0)) for m in RAGAS_METRICS}
    overall = sum(sub.values()) / len(sub) if sub else 0.0

    return {
        "pillar_score_pct": round(overall * 100, 1),
        "sub_scores"      : sub,
        "ragas_method"    : ragas_scores.get("ragas_method", "groq_direct"),
        "rubric_breakdown": {},
    }


# =============================================================================
# OVERALL SCORE
# =============================================================================

PILLAR_WEIGHTS = {
    "DAX"          : {"DAX":0.50,"M_QUERY":0.00,"Visual":0.00,"RAGAS":0.50},
    "M_QUERY"      : {"DAX":0.00,"M_QUERY":0.70,"Visual":0.00,"RAGAS":0.30},
    "SEMANTIC_MODEL": {"DAX":0.00,"M_QUERY":0.00,"Visual":0.00,"RAGAS":1.00},
    "VISUAL_JSON"  : {"DAX":0.00,"M_QUERY":0.00,"Visual":0.70,"RAGAS":0.30},
    "END_TO_END"   : {"DAX":0.40,"M_QUERY":0.20,"Visual":0.10,"RAGAS":0.30},
}


def compute_overall(dax, mq, vis, ragas, category) -> float:
    w      = PILLAR_WEIGHTS.get(category, PILLAR_WEIGHTS["END_TO_END"])
    total  = 0.0
    weight = 0.0

    for key, pillar_dict in [("DAX",dax),("M_QUERY",mq),("Visual",vis),("RAGAS",ragas)]:
        pct = pillar_dict.get("pillar_score_pct")
        wt  = w.get(key, 0)
        if pct is not None and wt > 0:
            total  += wt * _sf(pct) / 100
            weight += wt

    return round((total / weight) * 100, 1) if weight > 0 else 0.0


# =============================================================================
# MAIN ENTRY — score_result
# =============================================================================

def score_result(model_result: dict, prompt: dict, ragas_scores: Optional[dict] = None) -> dict:
    category = prompt.get("category", "END_TO_END")
    pillar   = prompt.get("pillar",   "ALL")

    dax_s    = compute_dax_pillar(model_result, prompt)
    mquery_s = compute_mquery_pillar(model_result, prompt)
    visual_s = compute_visual_pillar(model_result, prompt)
    ragas_s  = compute_ragas_pillar(ragas_scores)

    return {
        **model_result,
        "prompt_id"      : prompt.get("id",    ""),
        "prompt_title"   : prompt.get("title",  ""),
        "prompt_category": category,
        "prompt_pillar"  : pillar,
        "overall_pct"    : compute_overall(dax_s, mquery_s, visual_s, ragas_s, category),
        "dax_scores"     : dax_s,
        "mquery_scores"  : mquery_s,
        "visual_scores"  : visual_s,
        "ragas_scores"   : ragas_s,
    }


# =============================================================================
# AGGREGATE SCORES
# =============================================================================

def aggregate_scores(scored_results: list) -> dict:
    if not scored_results:
        return {}

    n = len(scored_results)

    per_prompt = []
    for r in scored_results:
        dc = r["dax_scores"]["classification"]
        mc = r["mquery_scores"]["classification"]
        vc = r["visual_scores"]["classification"]
        dax_pct    = r["dax_scores"].get("pillar_score_pct")
        mquery_pct = r["mquery_scores"].get("pillar_score_pct")
        visual_pct = r["visual_scores"].get("pillar_score_pct")
        per_prompt.append({
            "prompt_id"       : r.get("prompt_id",    ""),
            "prompt_title"    : r.get("prompt_title",  ""),
            "prompt_category" : r.get("prompt_category",""),
            "overall_pct"     : _sf(r.get("overall_pct")),
            "dax_pct"         : dax_pct,
            "mquery_pct"      : mquery_pct,
            "visual_pct"      : visual_pct,
            "ragas_pct"       : _sf(r["ragas_scores"].get("pillar_score_pct")),
            "latency_ms"      : r.get("latency_ms", 0),
            "dax_precision"   : _sf(dc.get("precision")),
            "dax_recall"      : _sf(dc.get("recall")),
            "dax_f1"          : _sf(dc.get("f1_score")),
            "dax_accuracy"    : _sf(dc.get("accuracy")),
            "mquery_precision": _sf(mc.get("precision")),
            "mquery_recall"   : _sf(mc.get("recall")),
            "mquery_f1"       : _sf(mc.get("f1_score")),
            "mquery_accuracy" : _sf(mc.get("accuracy")),
            "visual_precision": _sf(vc.get("precision")),
            "visual_recall"   : _sf(vc.get("recall")),
            "visual_f1"       : _sf(vc.get("f1_score")),
            "visual_accuracy" : _sf(vc.get("accuracy")),
        })

    def avg(key):
        vals = [p.get(key) for p in per_prompt if p.get(key) is not None]
        if not vals: return 0.0
        return round(sum(_sf(v) for v in vals) / len(vals), 3)

    def avg_pillar(key):
        vals = [p.get(key) for p in per_prompt if p.get(key) is not None]
        if not vals: return 0.0
        return round(sum(_sf(v) for v in vals) / len(vals), 1)

    def avg_clf_for_pillar(pct_key, clf_key):
        vals = [
            _sf(p.get(clf_key))
            for p in per_prompt
            if p.get(pct_key) is not None
        ]
        if not vals: return 0.0
        return round(sum(vals) / len(vals), 3)

    model_key   = scored_results[0].get("model",       "")
    model_label = scored_results[0].get("model_label", "")

    return {
        "model"        : model_key,
        "model_label"  : model_label,
        "total_prompts": n,
        "overall_pct"  : round(sum(_sf(r.get("overall_pct")) for r in scored_results) / n, 1),
        "avg_latency_ms": round(sum(r.get("latency_ms",0) for r in scored_results) / n, 1),
        "pillar_scores": {
            "DAX"    : avg_pillar("dax_pct")    / 100,
            "M_QUERY": avg_pillar("mquery_pct") / 100,
            "Visual" : avg_pillar("visual_pct") / 100,
            "RAGAS"  : avg("ragas_pct")          / 100,
        },
        "ragas_sub_scores": {
            m: round(sum(_sf(r["ragas_scores"]["sub_scores"].get(m)) for r in scored_results) / n, 3)
            for m in RAGAS_METRICS
        },
        "dax_sub_scores": {
            k: round(
                sum(_sf(r["dax_scores"]["sub_scores"].get(k))
                    for r in scored_results
                    if r["dax_scores"].get("pillar_score_pct") is not None) /
                max(sum(1 for r in scored_results
                        if r["dax_scores"].get("pillar_score_pct") is not None), 1),
            3)
            for k in ["dax_syntax_pass","hallucination_rate","function_correctness","pass_at_1"]
        },
        "mquery_sub_scores": {
            k: round(
                sum(_sf(r["mquery_scores"]["sub_scores"].get(k))
                    for r in scored_results
                    if r["mquery_scores"].get("pillar_score_pct") is not None) /
                max(sum(1 for r in scored_results
                        if r["mquery_scores"].get("pillar_score_pct") is not None), 1),
            3)
            for k in ["mquery_structure_pass","source_step_present","error_handling_present","step_completeness"]
        },
        "visual_sub_scores": {
            k: round(
                sum(_sf(r["visual_scores"]["sub_scores"].get(k))
                    for r in scored_results
                    if r["visual_scores"].get("pillar_score_pct") is not None) /
                max(sum(1 for r in scored_results
                        if r["visual_scores"].get("pillar_score_pct") is not None), 1),
            3)
            for k in ["visual_type_accuracy","field_binding_correct","json_structure_valid",
                      "has_color_rules","has_tooltip_config"]
        },
        "classification": {
            "DAX": {
                "precision": avg_clf_for_pillar("dax_pct", "dax_precision"),
                "recall"   : avg_clf_for_pillar("dax_pct", "dax_recall"),
                "f1_score" : avg_clf_for_pillar("dax_pct", "dax_f1"),
                "accuracy" : avg_clf_for_pillar("dax_pct", "dax_accuracy"),
            },
            "M_QUERY": {
                "precision": avg_clf_for_pillar("mquery_pct", "mquery_precision"),
                "recall"   : avg_clf_for_pillar("mquery_pct", "mquery_recall"),
                "f1_score" : avg_clf_for_pillar("mquery_pct", "mquery_f1"),
                "accuracy" : avg_clf_for_pillar("mquery_pct", "mquery_accuracy"),
            },
            "Visual": {
                "precision": avg_clf_for_pillar("visual_pct", "visual_precision"),
                "recall"   : avg_clf_for_pillar("visual_pct", "visual_recall"),
                "f1_score" : avg_clf_for_pillar("visual_pct", "visual_f1"),
                "accuracy" : avg_clf_for_pillar("visual_pct", "visual_accuracy"),
            },
        },
        "per_prompt": per_prompt,
    }
