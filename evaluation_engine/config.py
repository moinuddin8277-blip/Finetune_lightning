# =============================================================================
# config.py
# PowerBI Model Evaluation Framework
# All settings in one place — edit ONLY this file for configuration changes
# =============================================================================

import os
from dotenv import load_dotenv

load_dotenv()  # reads from .env file in same folder

# =============================================================================
# IMPORTANT — ONE MODEL AT A TIME
# =============================================================================
ACTIVE_MODEL = "q2k"   # OPTIONS: "q2k" | "q6k" | "groq"

# =============================================================================
# MODEL FILE PATHS
# =============================================================================

MODEL_PATHS = {
    "q2k": r"D:\12.4\llama-b8340-bin-win-cuda-12.4-x64\model\qwen2.5-coder-7b-instruct-q2_k.gguf",
    "q6k": r"D:\12.4\llama-b8340-bin-win-cuda-12.4-x64\model\qwen2.5-coder-7b-instruct-q6_k.gguf",
    "q6k_shard": r"D:\12.4\llama-b8340-bin-win-cuda-12.4-x64\model\qwen2.5-coder-7b-instruct-q6_k-00001-of-00002.gguf",
}

# =============================================================================
# LLAMA-SERVER CACHE SLOT PATHS
# =============================================================================

CACHE_PATHS = {
    "q2k" : r"D:\12.4\llama-b8340-bin-win-cuda-12.4-x64\slot_kv_8080",
    "q6k" : r"D:\12.4\llama-b8340-bin-win-cuda-12.4-x64\slot_kv_8081",
}

# =============================================================================
# LLAMA-SERVER COMMANDS
# =============================================================================

LLAMA_SERVER_COMMANDS = {

    "q2k": (
        r"D:\12.4\llama-b8340-bin-win-cuda-12.4-x64\llama-server.exe "
        r'--model "D:\12.4\llama-b8340-bin-win-cuda-12.4-x64\model\qwen2.5-coder-7b-instruct-q2_k.gguf" '
        r"--port 8080 "
        r"--n-gpu-layers 5 "
        r"--threads 6 "
        r"--ctx-size 2048 "
        r"--batch-size 64 "
        r"--ubatch-size 16 "
        r"--flash-attn auto "
        r"--kv-offload "
        r"--cache-ram 0 "
        r"--no-warmup "
        r"--no-webui "
        r'--slot-save-path "D:\12.4\llama-b8340-bin-win-cuda-12.4-x64\slot_kv_8080"'
    ),

    "q6k": (
        r"D:\12.4\llama-b8340-bin-win-cuda-12.4-x64\llama-server.exe "
        r'--model "D:\12.4\llama-b8340-bin-win-cuda-12.4-x64\model\qwen2.5-coder-7b-instruct-q6_k.gguf" '
        r"--port 8081 "
        r"--n-gpu-layers 10 "
        r"--threads 6 "
        r"--ctx-size 2048 "
        r"--batch-size 64 "
        r"--ubatch-size 16 "
        r"--flash-attn auto "
        r"--kv-offload "
        r"--cache-ram 0 "
        r"--no-warmup "
        r"--no-webui "
        r'--slot-save-path "D:\12.4\llama-b8340-bin-win-cuda-12.4-x64\slot_kv_8081"'
    ),
}

# =============================================================================
# MODEL SERVER ENDPOINTS
# =============================================================================

SERVER_URLS = {
    "q2k"  : "http://localhost:8080/v1",
    "q6k"  : "http://localhost:8081/v1",
    "groq" : "https://api.groq.com/openai/v1",
    "grok" : "https://api.groq.com/openai/v1",   # FIXED: was "grok"
}

ACTIVE_SERVER_URL = SERVER_URLS[ACTIVE_MODEL]

# =============================================================================
# GROQ API
# =============================================================================

GROQ_API_KEY      = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL_ID     = "openai/gpt-oss-120b"
GROQ_TEMPERATURE  = 0
GROQ_TOP_P        = 1
GROQ_MAX_TOKENS   = 1024

# =============================================================================
# INFERENCE SETTINGS
# =============================================================================

TEMP_PASS1   = 0.0
TOP_P_PASS1  = 1.0
TEMP_PASSK   = 0.7
TOP_P_PASSK  = 0.95
MAX_TOKENS   = 1024
TIMEOUT_SECS = 120

# =============================================================================
# RAGAS JUDGE
# =============================================================================

RAGAS_JUDGE_MODEL = "openai/gpt-oss-120b"

# =============================================================================
# SCORING RUBRIC WEIGHTS
# =============================================================================

RUBRIC_WEIGHTS = {
    "syntactic_correctness" : 0.30,
    "runs_without_error"    : 0.30,
    "best_practices"        : 0.25,
    "handles_edge_cases"    : 0.15,
}

# =============================================================================
# THREE COMPARISON PILLARS
# =============================================================================

PILLARS = ["DAX", "M_QUERY", "Visual", "RAGAS"]

DAX_METRICS = [
    "dax_syntax_pass",
    "hallucination_rate",
    "pass_at_1",
    "function_correctness",
]

VISUAL_METRICS = [
    "visual_type_accuracy",
    "field_binding_correct",
    "json_structure_valid",
    "has_color_rules",
    "has_tooltip_config",
]

RAGAS_METRICS = [
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
    "context_recall",
]

# =============================================================================
# OUTPUT PATHS
# =============================================================================

RESULTS_DIR   = "results"
RESULTS_JSON  = f"{RESULTS_DIR}/results_{ACTIVE_MODEL}.json"
RESULTS_CSV   = f"{RESULTS_DIR}/results_{ACTIVE_MODEL}.csv"
COMBINED_JSON = f"{RESULTS_DIR}/results_all.json"

# =============================================================================
# DISPLAY LABELS AND COLORS
# =============================================================================

MODEL_LABELS = {
    "q2k"  : "Q2_K Baseline",
    "q6k"  : "Q6_K Post-FT",
    "groq" : "GPT OSS 120B (GROQ)",   # FIXED: was "grok" / "Grok 120B"
    # Keep backward-compat alias so old results_all.json with key "grok" still renders
    "grok" : "GPT OSS 120B (GROQ)",
}

MODEL_COLORS = {
    "q2k"  : "#EF4444",   # red
    "q6k"  : "#3B82F6",   # blue
    "groq" : "#10B981",   # green
    "grok" : "#10B981",   # backward-compat alias
}

# =============================================================================
# CLASSIFICATION METRIC FORMULAS — displayed as captions under charts
# FIX: dashboard.py imports this; it was missing from config.py entirely
# =============================================================================

CLASSIFICATION_FORMULAS = {
    "precision" : "Precision  = TP / (TP + FP)  — of all predicted positives, how many were correct",
    "recall"    : "Recall     = TP / (TP + FN)  — of all actual positives, how many were found",
    "f1_score"  : "F1 Score   = 2 × (P × R) / (P + R)  — harmonic mean of Precision and Recall",
    "accuracy"  : "Accuracy   = (TP + TN) / (TP + TN + FP + FN)  — overall correct predictions",
}