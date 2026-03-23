# =============================================================================
# model_runner.py
# PowerBI Model Evaluation Framework
#
# FIXES applied:
#   FIX-1  call_groq used hardcoded model_key="grok" → now uses ACTIVE_MODEL
#          This caused results to be stored under key "grok" even when running
#          as ACTIVE_MODEL="groq", breaking load_detail() in dashboard.py
#   FIX-2  Added retry with exponential backoff for 429 rate-limit errors
#          P04/P05/P08/P09 were all failing silently with empty responses
#   FIX-3  label variable was referenced but never defined in the unknown-model
#          branch — replaced with ACTIVE_MODEL
# =============================================================================

import time
import json
import requests
import psutil
from groq import Groq
from config import (
    ACTIVE_MODEL,
    SERVER_URLS,
    GROQ_API_KEY,
    GROQ_MODEL_ID,
    GROQ_TEMPERATURE,
    GROQ_TOP_P,
    GROQ_MAX_TOKENS,
    TEMP_PASS1,
    TOP_P_PASS1,
    MAX_TOKENS,
    TIMEOUT_SECS,
    MODEL_LABELS,
    LLAMA_SERVER_COMMANDS,
)

# =============================================================================
# SYSTEM PROMPT
# =============================================================================

SYSTEM_PROMPT = """You are a senior Power BI developer and DAX expert.
You write clean, efficient, production-ready DAX measures, M-Query transformations,
and Power BI visual configurations.

Rules you must follow:
- Output ONLY the requested code or configuration. No preamble, no explanation unless asked.
- For DAX measures: always use the VAR...RETURN pattern for readability.
- For DAX: only reference tables and columns that exist in the provided schema context.
- For M-Query: always use the let...in structure.
- For Visual JSON: output valid JSON only.
- Handle edge cases (BLANK values, division by zero, missing data) explicitly.
- Follow Power BI best practices at all times."""


# =============================================================================
# HARDWARE MONITORS
# =============================================================================

def get_vram_gb() -> float:
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info   = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return round(info.used / 1024**3, 2)
    except Exception:
        return None


def get_gpu_power_watts() -> float:
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mw     = pynvml.nvmlDeviceGetPowerUsage(handle)
        return round(mw / 1000, 1)
    except Exception:
        return None


def get_cpu_percent() -> float:
    try:
        return psutil.cpu_percent(interval=0.1)
    except Exception:
        return None


def collect_hw_snapshot() -> dict:
    return {
        "vram_gb"    : get_vram_gb(),
        "gpu_watts"  : get_gpu_power_watts(),
        "cpu_percent": get_cpu_percent(),
    }


# =============================================================================
# OUTPUT QUALITY CHECKS
# =============================================================================

def check_empty_output(text: str) -> bool:
    return not bool(text and text.strip())


def check_truncated_output(text: str, max_tokens: int = MAX_TOKENS) -> bool:
    if not text:
        return False
    text = text.strip()
    open_p  = text.count("(")
    close_p = text.count(")")
    if open_p > close_p:
        return True
    if text and text[-1].isalnum():
        return True
    return False


# =============================================================================
# SERVER HEALTH CHECK
# =============================================================================

def check_server_health(model_key: str) -> bool:
    server_url = SERVER_URLS.get(model_key, "")

    if "api.groq.com" in server_url or "anthropic.com" in server_url:
        if GROQ_API_KEY:
            print(f"  [OK] {MODEL_LABELS.get(model_key, model_key)} — API model, no server needed.")
            return True
        else:
            print(f"  [ERROR] GROQ_API_KEY not set in .env file")
            return False

    base_url   = server_url.replace("/v1", "")
    health_url = f"{base_url}/health"
    try:
        resp = requests.get(health_url, timeout=5)
        if resp.status_code == 200:
            print(f"  [OK] {MODEL_LABELS.get(model_key, model_key)} server running at {base_url}")
            return True
        else:
            print(f"  [WARN] Server responded with status {resp.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print(f"  [ERROR] Cannot reach server at {base_url}")
        print(f"  Start it with:\n  {LLAMA_SERVER_COMMANDS.get(model_key, 'N/A')}")
        return False
    except Exception as e:
        print(f"  [ERROR] Health check failed: {e}")
        return False


# =============================================================================
# LLAMA-SERVER CALLER (Q2_K and Q6_K)
# =============================================================================

def call_llama_server(
    model_key   : str,
    prompt_text : str,
    context     : str = "",
    temperature : float = TEMP_PASS1,
    top_p       : float = TOP_P_PASS1,
    max_tokens  : int   = MAX_TOKENS,
) -> dict:
    base_url   = SERVER_URLS[model_key]
    endpoint   = f"{base_url}/chat/completions"
    model_name = MODEL_LABELS[model_key]

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if context:
        messages.append({"role": "system", "content": f"Schema and Context:\n{context}"})
    messages.append({"role": "user", "content": prompt_text})

    payload = {
        "model"      : "local-model",
        "messages"   : messages,
        "temperature": temperature,
        "top_p"      : top_p,
        "max_tokens" : max_tokens,
        "stream"     : False,
    }

    hw_before  = collect_hw_snapshot()
    start_time = time.time()

    try:
        response   = requests.post(
            endpoint,
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=TIMEOUT_SECS,
        )
        latency_ms = round((time.time() - start_time) * 1000)
        hw_after   = collect_hw_snapshot()

        if response.status_code != 200:
            return _build_result(
                model_key, model_name,
                success=False,
                error=f"HTTP {response.status_code}: {response.text[:200]}",
                response_text="",
                latency_ms=latency_ms,
                hw_before=hw_before, hw_after=hw_after,
                prompt_tokens=0, output_tokens=0,
            )

        data          = response.json()
        response_text = data["choices"][0]["message"]["content"]
        prompt_tokens = data.get("usage", {}).get("prompt_tokens", 0)
        output_tokens = data.get("usage", {}).get("completion_tokens", 0)

        return _build_result(
            model_key, model_name,
            success=True, error=None,
            response_text=response_text,
            latency_ms=latency_ms,
            hw_before=hw_before, hw_after=hw_after,
            prompt_tokens=prompt_tokens, output_tokens=output_tokens,
        )

    except requests.exceptions.Timeout:
        hw_after = collect_hw_snapshot()
        return _build_result(
            model_key, model_name,
            success=False, error=f"Timeout after {TIMEOUT_SECS}s",
            response_text="", latency_ms=TIMEOUT_SECS * 1000,
            hw_before=hw_before, hw_after=hw_after,
            prompt_tokens=0, output_tokens=0,
        )
    except Exception as e:
        hw_after = collect_hw_snapshot()
        return _build_result(
            model_key, model_name,
            success=False, error=str(e),
            response_text="", latency_ms=0,
            hw_before=hw_before, hw_after=hw_after,
            prompt_tokens=0, output_tokens=0,
        )


# =============================================================================
# GROQ CALLER — FIX-1 + FIX-2
# =============================================================================

def call_groq(
    prompt_text : str,
    context     : str = "",
    temperature : float = GROQ_TEMPERATURE,
    top_p       : float = GROQ_TOP_P,
    max_tokens  : int   = GROQ_MAX_TOKENS,
) -> dict:
    """
    Send a prompt to Groq API.
    FIX-1: model_key now uses ACTIVE_MODEL (was hardcoded "grok")
    FIX-2: retries up to 4 times on 429 rate-limit with exponential backoff
    """
    # FIX-1: use ACTIVE_MODEL so result dict carries the right key
    model_key  = ACTIVE_MODEL
    model_name = MODEL_LABELS.get(model_key, model_key)

    if not GROQ_API_KEY:
        return _build_result(
            model_key, model_name,
            success=False, error="GROQ_API_KEY not set in .env file",
            response_text="", latency_ms=0,
            hw_before={}, hw_after={},
            prompt_tokens=0, output_tokens=0,
        )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if context:
        messages.append({"role": "system", "content": f"Schema and Context:\n{context}"})
    messages.append({"role": "user", "content": prompt_text})

    hw_before  = {"vram_gb": None, "gpu_watts": None, "cpu_percent": get_cpu_percent()}
    start_time = time.time()

    client = Groq(api_key=GROQ_API_KEY)

    # FIX-2: retry on 429 with exponential backoff
    max_retries = 4
    retry_delays = [0.2, 0.3, 0.4 , 0.5]   # seconds between retries

    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            response  = client.chat.completions.create(
                model=GROQ_MODEL_ID, messages=messages,
                temperature=temperature, top_p=top_p, max_tokens=max_tokens,
            )
            latency_ms    = round((time.time() - start_time) * 1000)
            response_text = response.choices[0].message.content
            prompt_tokens = response.usage.prompt_tokens
            output_tokens = response.usage.completion_tokens

            hw_after = {"vram_gb": None, "gpu_watts": None, "cpu_percent": get_cpu_percent()}
            return _build_result(
                model_key, model_name,
                success=True, error=None,
                response_text=response_text,
                latency_ms=latency_ms,
                hw_before=hw_before, hw_after=hw_after,
                prompt_tokens=prompt_tokens, output_tokens=output_tokens,
            )

        except Exception as e:
            last_error = str(e)
            # FIX-2: detect 429 rate-limit and wait before retrying
            if "429" in last_error and attempt < max_retries:
                wait = retry_delays[attempt]
                print(f"\n    ⏳ Rate limit hit. Waiting {wait}s before retry "
                      f"{attempt + 1}/{max_retries}...")
                time.sleep(wait)
                continue
            # Any other error or exhausted retries — fall through
            break

    hw_after = {"vram_gb": None, "gpu_watts": None, "cpu_percent": None}
    return _build_result(
        model_key, model_name,
        success=False, error=last_error,
        response_text="", latency_ms=0,
        hw_before=hw_before, hw_after=hw_after,
        prompt_tokens=0, output_tokens=0,
    )


# =============================================================================
# RESULT BUILDER
# =============================================================================

def _build_result(
    model_key, model_name,
    success, error,
    response_text, latency_ms,
    hw_before, hw_after,
    prompt_tokens, output_tokens,
) -> dict:
    is_empty     = check_empty_output(response_text)
    is_truncated = check_truncated_output(response_text)

    vram_gb   = hw_after.get("vram_gb")    or hw_before.get("vram_gb")
    gpu_watts = hw_after.get("gpu_watts")  or hw_before.get("gpu_watts")
    cpu_pct   = hw_after.get("cpu_percent")

    alerts = []
    if vram_gb   and vram_gb   > 7.5   : alerts.append(f"VRAM > 7.5 GB ({vram_gb} GB)")
    if latency_ms > 5000               : alerts.append(f"Latency > 5s ({latency_ms}ms)")
    if cpu_pct   and cpu_pct   > 90    : alerts.append(f"CPU > 90% ({cpu_pct}%)")
    if is_empty                        : alerts.append("EMPTY OUTPUT")
    if is_truncated                    : alerts.append("TRUNCATED OUTPUT")

    return {
        "model"         : model_key,
        "model_label"   : model_name,
        "success"       : success,
        "error"         : error,
        "response_text" : response_text,
        "prompt_tokens" : prompt_tokens,
        "output_tokens" : output_tokens,
        "latency_ms"    : latency_ms,
        "vram_gb"       : vram_gb,
        "gpu_watts"     : gpu_watts,
        "cpu_percent"   : cpu_pct,
        "is_empty"      : is_empty,
        "is_truncated"  : is_truncated,
        "alerts"        : alerts,
    }


# =============================================================================
# UNIFIED CALLER
# =============================================================================

def run_prompt(prompt: dict, sample_index: int = 0) -> dict:
    prompt_text = prompt["prompt"]
    context     = prompt.get("context", "")

    print(f"  Running {prompt['id']} | {prompt['title']} "
          f"→ [{MODEL_LABELS.get(ACTIVE_MODEL, ACTIVE_MODEL)}]", end="", flush=True)

    if ACTIVE_MODEL in ("q2k", "q6k"):
        result = call_llama_server(ACTIVE_MODEL, prompt_text, context)
    elif ACTIVE_MODEL in ("groq", "grok") or "api.groq.com" in SERVER_URLS.get(ACTIVE_MODEL, ""):
        result = call_groq(prompt_text, context)
    else:
        result = _build_result(
            ACTIVE_MODEL, MODEL_LABELS.get(ACTIVE_MODEL, ACTIVE_MODEL),
            success=False, error=f"Unknown model: {ACTIVE_MODEL}. Use: q2k | q6k | groq",
            response_text="", latency_ms=0,
            hw_before={}, hw_after={},
            prompt_tokens=0, output_tokens=0,
        )

    result["prompt_id"]       = prompt["id"]
    result["prompt_title"]    = prompt["title"]
    result["prompt_category"] = prompt["category"]
    result["prompt_pillar"]   = prompt["pillar"]
    result["sample_index"]    = sample_index

    if result["success"]:
        vram_str  = f", VRAM:{result['vram_gb']}GB"   if result["vram_gb"]   else ""
        watts_str = f", {result['gpu_watts']}W"        if result["gpu_watts"] else ""
        cpu_str   = f", CPU:{result['cpu_percent']}%"  if result["cpu_percent"] else ""
        print(f" ✓ ({result['latency_ms']}ms, "
              f"{result['output_tokens']} tokens"
              f"{vram_str}{watts_str}{cpu_str})")
    else:
        print(f" ✗ ERROR: {result['error'][:120]}")

    for alert in result["alerts"]:
        print(f"    ⚠ ALERT: {alert}")

    return result


def run_all_prompts(prompts: list) -> list:
    print(f"\n{'='*60}")
    print(f"Running {len(prompts)} prompts against: {MODEL_LABELS.get(ACTIVE_MODEL, ACTIVE_MODEL)}")
    print(f"{'='*60}")

    print("\nChecking server health...")
    server_ok = check_server_health(ACTIVE_MODEL)
    if not server_ok:
        print("\n[ABORT] Server not available. Please start the llama-server first.\n")
        return []

    print()
    results = []
    for i, prompt in enumerate(prompts, 1):
        print(f"[{i:02d}/{len(prompts)}]", end=" ")
        result = run_prompt(prompt, sample_index=i)
        results.append(result)
        time.sleep(0.5)

    success_count   = sum(1 for r in results if r["success"])
    total_latency   = sum(r["latency_ms"] for r in results)
    empty_count     = sum(1 for r in results if r.get("is_empty"))
    truncated_count = sum(1 for r in results if r.get("is_truncated"))
    all_alerts      = [a for r in results for a in r.get("alerts", [])]

    print(f"\n{'='*60}")
    print(f"Complete : {success_count}/{len(prompts)} successful")
    print(f"Total    : {total_latency/1000:.1f}s | Avg: {total_latency//len(results)}ms")
    print(f"Empty    : {empty_count} | Truncated: {truncated_count}")
    if all_alerts:
        print(f"Alerts   : {len(all_alerts)} total")
    print(f"{'='*60}\n")

    return results
