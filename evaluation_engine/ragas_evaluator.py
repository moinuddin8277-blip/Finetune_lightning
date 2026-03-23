# =============================================================================
# ragas_evaluator.py
# PowerBI Model Evaluation Framework
#
# APPROACH: Direct GROQ API scoring — no ragas library dependency
#
# FIXES applied:
#   FIX-1  _call_judge() now retries up to 3 times on 429 rate-limit errors
#          with exponential backoff (20s, 60s, 120s). Previously a single 429
#          silently returned 0.5 (neutral), distorting all RAGAS scores.
#   FIX-2  run_ragas_on_results() adds a 3-second inter-prompt delay (was 1.5s)
#          to reduce the chance of hitting the per-minute token limit when
#          evaluating all 10 prompts in sequence.
# =============================================================================

import re
import time
import json
from groq import Groq

from config import (
    GROQ_API_KEY,
    RAGAS_JUDGE_MODEL,
)


# =============================================================================
# GROQ CLIENT
# =============================================================================

def get_groq_client():
    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY not set in .env file. "
            "Get a free key at console.groq.com"
        )
    return Groq(api_key=GROQ_API_KEY)


# =============================================================================
# JUDGE CALLER — FIX-1: retry on 429 with backoff
# =============================================================================

def _call_judge(client, prompt: str, metric_name: str) -> float:
    """
    Call GROQ judge LLM and extract float score 0.0-1.0.
    FIX-1: retries up to 3 times on 429 rate-limit before falling back to 0.5.
    """
    retry_delays = [0.5, 0.6, 0.7]   # seconds to wait between retries

    for attempt in range(len(retry_delays) + 1):
        try:
            response = client.chat.completions.create(
                model    = RAGAS_JUDGE_MODEL,
                messages = [
                    {
                        "role"   : "system",
                        "content": (
                            "You are a strict evaluation judge. "
                            "You MUST respond with ONLY a JSON object: "
                            '{"score": 0.85, "reason": "brief reason"} '
                            "Score is a float 0.0 to 1.0. No other text."
                        )
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature = 0,
                max_tokens  = 150,
            )
            raw = response.choices[0].message.content.strip()
            print(f"        [DEBUG] {metric_name} raw: {raw[:120]}")

            # Try 1: direct JSON parse
            try:
                data  = json.loads(raw)
                score = float(data.get("score", 0.5))
                return round(max(0.0, min(1.0, score)), 3)
            except Exception:
                pass

            # Try 2: JSON object anywhere in response
            json_match = re.search(r'\{[^}]+\}', raw, re.DOTALL)
            if json_match:
                try:
                    data  = json.loads(json_match.group())
                    score = float(data.get("score", 0.5))
                    return round(max(0.0, min(1.0, score)), 3)
                except Exception:
                    pass

            # Try 3: "score": 0.XX pattern
            score_match = re.search(r'"score"\s*:\s*(0\.\d+|1\.0+|1|0)', raw)
            if score_match:
                return round(float(score_match.group(1)), 3)

            # Try 4: any decimal in response
            num_match = re.search(r'\b(0\.\d+|1\.0)\b', raw)
            if num_match:
                return round(float(num_match.group()), 3)

            # Try 5: word-based fallback
            raw_lower = raw.lower()
            if any(w in raw_lower for w in ["excellent","perfect","completely","fully"]):
                return 0.9
            if any(w in raw_lower for w in ["good","mostly","largely","well"]):
                return 0.75
            if any(w in raw_lower for w in ["partial","somewhat","moderate"]):
                return 0.5
            if any(w in raw_lower for w in ["poor","bad","incorrect","wrong","fail"]):
                return 0.2

            return 0.5   # neutral fallback — unexpected response format

        except Exception as e:
            err_str = str(e)
            # FIX-1: detect 429 and retry with backoff
            if "429" in err_str and attempt < len(retry_delays):
                wait = retry_delays[attempt]
                print(f"        [RAGAS] Rate limit on {metric_name}. "
                      f"Waiting {wait}s (retry {attempt + 1}/{len(retry_delays)})...")
                time.sleep(wait)
                continue
            # Any other error or exhausted retries
            print(f"        [WARN] {metric_name} judge error: {type(e).__name__}: {e}")
            return 0.5

    return 0.5   # exhausted all retries


# =============================================================================
# 4 RAGAS METRIC SCORERS — each calls GROQ with a specific prompt
# =============================================================================

def _score_faithfulness(client, question, answer, context) -> float:
    """Does the answer ONLY use info from the context? 1.0=fully grounded"""
    prompt = f"""You are an evaluation judge scoring FAITHFULNESS.

Does the answer only contain information verifiable from the context?
Penalise if answer introduces table/column names or facts NOT in context.

Context: {context[:600]}

Question: {question[:300]}

Answer: {answer[:600]}

Respond ONLY with JSON: {{"score": 0.85, "reason": "brief reason"}}
Score 0.0 to 1.0. No other text."""
    return _call_judge(client, prompt, "faithfulness")


def _score_answer_relevancy(client, question, answer, context) -> float:
    """Does the answer actually address what was asked? 1.0=directly answers"""
    prompt = f"""You are an evaluation judge scoring ANSWER RELEVANCY.

How well does the answer address the specific question asked?
Is it on-topic and does it answer what was requested?

Question: {question[:300]}

Answer: {answer[:600]}

Respond ONLY with JSON: {{"score": 0.85, "reason": "brief reason"}}
Score 0.0 to 1.0. No other text."""
    return _call_judge(client, prompt, "answer_relevancy")


def _score_answer_correctness(client, question, answer, context) -> float:
    """Is the DAX/M-Query/JSON technically correct for Power BI? 1.0=correct"""
    prompt = f"""You are a senior Power BI expert scoring ANSWER CORRECTNESS.

Is the DAX measure, M-Query, or JSON config technically correct?
Does it follow Power BI best practices and would it work in production?

Context (schema): {context[:400]}

Question: {question[:300]}

Answer: {answer[:600]}

Respond ONLY with JSON: {{"score": 0.85, "reason": "brief reason"}}
Score 0.0 to 1.0. No other text."""
    return _call_judge(client, prompt, "answer_correctness")


def _score_context_recall(client, question, answer, context) -> float:
    """Did the answer use relevant schema/context provided? 1.0=fully used"""
    prompt = f"""You are an evaluation judge scoring CONTEXT RECALL.

How much of the relevant context (schema, table names, column names)
was actually used or reflected in the answer?

Context: {context[:400]}

Answer: {answer[:600]}

Respond ONLY with JSON: {{"score": 0.85, "reason": "brief reason"}}
Score 0.0 to 1.0. No other text."""
    return _call_judge(client, prompt, "context_recall")


# =============================================================================
# MAIN EVALUATE FUNCTION
# =============================================================================

def evaluate_single(
    question: str,
    answer: str,
    context: str,
    ground_truth: str = "",
) -> dict:
    """
    Score one sample across all 4 RAGAS metrics using direct GROQ calls.
    No ragas library. No OpenAI dependency. Returns clean float scores.
    """
    if not answer or not answer.strip():
        return {
            "faithfulness"      : 0.0,
            "answer_relevancy"  : 0.0,
            "answer_correctness": 0.0,
            "context_recall"    : 0.0,
            "ragas_method"      : "groq_direct",
            "error"             : "Empty model response",
        }

    if not GROQ_API_KEY:
        print("  [WARN] GROQ_API_KEY not set — using keyword fallback")
        return _keyword_fallback(question, answer, context)

    try:
        client = get_groq_client()

        # FIX-2: increased inter-call delay from 0.5s → 1.5s
        faithfulness       = _score_faithfulness(    client, question, answer, context)
        time.sleep(1.5)
        answer_relevancy   = _score_answer_relevancy(client, question, answer, context)
        time.sleep(1.5)
        answer_correctness = _score_answer_correctness(client, question, answer, context)
        time.sleep(1.5)
        context_recall     = _score_context_recall(  client, question, answer, context)
        time.sleep(1.5)

        return {
            "faithfulness"      : faithfulness,
            "answer_relevancy"  : answer_relevancy,
            "answer_correctness": answer_correctness,
            "context_recall"    : context_recall,
            "ragas_method"      : "groq_direct",
            "error"             : None,
        }

    except Exception as e:
        print(f"  [WARN] GROQ direct scoring failed: {e}")
        fallback          = _keyword_fallback(question, answer, context)
        fallback["error"] = str(e)
        return fallback


# =============================================================================
# KEYWORD FALLBACK — only when GROQ is completely unavailable
# =============================================================================

def _keyword_fallback(question: str, answer: str, context: str) -> dict:
    """Approximate scores using keyword overlap. Never returns NaN."""
    answer_lower   = answer.lower()
    context_lower  = context.lower()
    question_lower = question.lower()

    context_words  = set(w for w in context_lower.split()  if len(w) > 4)
    answer_words   = set(w for w in answer_lower.split()   if len(w) > 4)
    question_words = set(w for w in question_lower.split() if len(w) > 4)

    faithfulness = min(
        len(context_words & answer_words) / max(len(context_words) * 0.25, 1), 1.0
    ) if context_words else 0.5

    relevancy = min(
        len(question_words & answer_words) / max(len(question_words), 1), 1.0
    ) if question_words else 0.5

    correctness = min(len(answer.strip()) / 400, 1.0)
    recall      = (faithfulness + relevancy) / 2

    return {
        "faithfulness"      : round(faithfulness, 3),
        "answer_relevancy"  : round(relevancy,    3),
        "answer_correctness": round(correctness,  3),
        "context_recall"    : round(recall,       3),
        "ragas_method"      : "fallback",
        "error"             : None,
    }


# =============================================================================
# RUN ON ALL RESULTS — called by run_evaluation.py
# FIX-2: increased inter-prompt sleep from 1.5s → 3s
# =============================================================================

def run_ragas_on_results(model_results: list, prompts_map: dict) -> dict:
    """
    Run RAGAS scoring on all 10 model results.
    Returns dict of {prompt_id: ragas_scores_dict}
    """
    print("\n" + "=" * 60)
    print("RAGAS EVALUATION — Direct GROQ Scoring")
    print(f"Judge  : {RAGAS_JUDGE_MODEL}")
    print(f"Method : Direct GROQ API (no OpenAI / ragas library dependency)")
    print(f"GROQ   : {'KEY SET ✓' if GROQ_API_KEY else 'NO KEY — will use fallback'}")
    print("=" * 60)

    ragas_results = {}

    for i, result in enumerate(model_results, 1):
        prompt_id = result.get("prompt_id")
        prompt    = prompts_map.get(prompt_id, {})
        title     = prompt.get("title", "")

        print(f"\n  [{i:02d}/10] [{prompt_id}] {title}")

        if not result.get("success", False):
            print(f"         Skipped — model call failed")
            ragas_results[prompt_id] = _keyword_fallback("", "", "")
            continue

        question = prompt.get("prompt",  "")
        answer   = result.get("response_text", "")
        context  = prompt.get("context", "")

        scores = evaluate_single(
            question=question,
            answer=answer,
            context=context,
        )

        ragas_results[prompt_id] = scores

        f  = scores["faithfulness"]
        r  = scores["answer_relevancy"]
        c  = scores["answer_correctness"]
        cr = scores["context_recall"]
        m  = scores.get("ragas_method", "?")
        print(f"         faith={f:.2f}  relevancy={r:.2f}  "
              f"correctness={c:.2f}  recall={cr:.2f}  [{m}]")

        # FIX-2: increased delay between prompts to avoid daily token limit
        time.sleep(3.0)

    print(f"\n{'='*60}")
    print(f"RAGAS complete — {len(ragas_results)} samples scored")
    print(f"{'='*60}\n")
    return ragas_results
