"""
src/training/model_loader.py
────────────────────────────
Model loading via Unsloth FastLanguageModel.

Sources (set model.source in training_config.yaml):
  "local"      → model already on LightningAI disk — fastest, no download
  "huggingface"→ download from HuggingFace Hub
  "azure_blob" → download from Azure Blob Storage

NEVER pass BitsAndBytesConfig directly — Unsloth handles NF4 internally.
For evaluation (non-Unsloth), BitsAndBytesConfig IS used via _load_hf_model().
"""
from __future__ import annotations
import logging, os
from pathlib import Path
from typing import Any
import torch

logger = logging.getLogger(__name__)


def _resolve_model_path(model_cfg: dict) -> str:
    source = model_cfg.get("source", "huggingface")

    if source == "local":
        path = model_cfg.get("local_model_path", "")
        if not path:
            raise ValueError(
                "model.local_model_path not set in training_config.yaml\n"
                "Set it to the Qwen model folder on LightningAI, e.g.:\n"
                "  /teamspace/studios/this_studio/models/qwen2.5-coder-7b-instruct")
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Local model path not found: {path}\n"
                "Check model.local_model_path in training_config.yaml")
        logger.info("Model source: LOCAL → %s", path)
        return path

    elif source == "azure_blob":
        blob_cfg = model_cfg.get("azure_blob", {})
        local_dir = blob_cfg.get("local_download_dir", "model_cache/")
        return _download_from_blob(blob_cfg, local_dir)

    else:  # huggingface
        path = model_cfg.get("hf_model_id", "Qwen/Qwen2.5-Coder-7B-Instruct")
        logger.info("Model source: HUGGINGFACE → %s", path)
        return path


def _download_from_blob(blob_cfg: dict, local_dir: str) -> str:
    try:
        from azure.storage.blob import BlobServiceClient
        from azure.identity import DefaultAzureCredential
    except ImportError:
        raise ImportError("pip install azure-storage-blob azure-identity")
    account_url = f"https://{blob_cfg['account_name']}.blob.core.windows.net"
    prefix = blob_cfg.get("model_blob_prefix", "")
    os.makedirs(local_dir, exist_ok=True)
    client = BlobServiceClient(account_url=account_url, credential=DefaultAzureCredential())
    cc     = client.get_container_client(blob_cfg["container_name"])
    blobs  = list(cc.list_blobs(name_starts_with=prefix))
    if not blobs:
        raise FileNotFoundError(f"No blobs at {account_url}/{blob_cfg['container_name']}/{prefix}")
    for blob in blobs:
        rel  = blob.name[len(prefix):].lstrip("/")
        dest = Path(local_dir) / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            cc.get_blob_client(blob.name).download_blob().readinto(f)
    logger.info("Model downloaded to: %s", local_dir)
    return local_dir


def load_model_and_tokenizer(model_cfg: dict, lora_cfg: dict) -> tuple:
    """Load Qwen2.5-Coder-7B-Instruct + apply QLoRA via Unsloth."""
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        raise ImportError("pip install 'unsloth[colab-new]'")

    import mlflow

    model_path   = _resolve_model_path(model_cfg)
    load_in_4bit = model_cfg.get("load_in_4bit", True)
    dtype_str    = model_cfg.get("dtype", "bfloat16")
    dtype        = torch.bfloat16 if dtype_str == "bfloat16" else torch.float16
    max_seq_len  = model_cfg.get("max_seq_length", 4096)

    # Unsloth handles BnB NF4 config internally — just pass load_in_4bit
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name        = model_path,
        max_seq_length    = max_seq_len,
        dtype             = dtype,
        load_in_4bit      = load_in_4bit,
        trust_remote_code = True,
    )

    target_modules = lora_cfg.get("target_modules", [
        "q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    model = FastLanguageModel.get_peft_model(
        model,
        r                          = lora_cfg["r"],
        target_modules             = target_modules,
        lora_alpha                 = lora_cfg["lora_alpha"],
        lora_dropout               = lora_cfg.get("lora_dropout", 0.05),
        bias                       = lora_cfg.get("bias", "none"),
        use_gradient_checkpointing = lora_cfg.get("use_gradient_checkpointing", "unsloth"),
        random_state               = 42,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct       = trainable / total * 100
    logger.info("Model ready | trainable=%s/%s (%.3f%%)", f"{trainable:,}", f"{total:,}", pct)

    try:
        mlflow.log_param("model_path",     model_path)
        mlflow.log_param("model_source",   model_cfg.get("source", "huggingface"))
        mlflow.log_param("max_seq_length", max_seq_len)
        mlflow.log_param("load_in_4bit",   load_in_4bit)
        mlflow.log_param("lora_rank",      lora_cfg["r"])
        mlflow.log_param("lora_alpha",     lora_cfg["lora_alpha"])
        mlflow.log_param("trainable_pct",  round(pct, 4))
    except Exception:
        pass

    return model, tokenizer


def save_lora_adapter(model, tokenizer, adapter_path: str) -> None:
    os.makedirs(adapter_path, exist_ok=True)
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    logger.info("LoRA adapter saved: %s", adapter_path)


def load_hf_model_for_eval(model_name: str, adapter_path: str | None = None,
                            load_in_8bit: bool = True):
    """
    Load model for evaluation using BitsAndBytesConfig.
    (NOT via Unsloth — evaluation uses plain HuggingFace.)
    BitsAndBytesConfig is used here, NOT direct load_in_8bit arg.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if load_in_8bit:
        quant_cfg = BitsAndBytesConfig(load_in_8bit=True)
        extra     = dict(quantization_config=quant_cfg)
    else:
        extra = dict(torch_dtype=torch.bfloat16)

    tok_path  = adapter_path if (adapter_path and Path(adapter_path).exists()) else model_name
    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, device_map="auto", trust_remote_code=True, **extra)

    if adapter_path and Path(adapter_path).exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        logger.info("LoRA adapter applied: %s", adapter_path)

    model.eval()
    return model, tokenizer
