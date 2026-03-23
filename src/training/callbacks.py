"""
src/training/callbacks.py
Pylance fix: TYPE_CHECKING import + type: ignore[assignment] on direct imports.
No module-level re-assignment of TrainerCallback.
"""
from __future__ import annotations
import logging, math, time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

logger = logging.getLogger(__name__)

try:
    import torch; _TORCH = True
except ImportError:
    _TORCH = False

try:
    from transformers import (
        TrainerCallback,    # type: ignore[assignment]
        TrainerControl,     # type: ignore[assignment]
        TrainerState,       # type: ignore[assignment]
        TrainingArguments,  # type: ignore[assignment]
    ); _HF = True
except ImportError:
    _HF = False
    class TrainerCallback:   # type: ignore[no-redef]
        pass
    class TrainerControl:    # type: ignore[no-redef]
        pass
    class TrainerState:      # type: ignore[no-redef]
        pass
    class TrainingArguments: # type: ignore[no-redef]
        pass

try:
    import mlflow; _ML = True
except ImportError:
    _ML = False


def _metric(k, v, step=None):
    if _ML:
        try: mlflow.log_metric(k, float(v), step=step)
        except Exception: pass

def _param(k, v):
    if _ML:
        try: mlflow.log_param(k, v)
        except Exception: pass


class PerplexityCallback(TrainerCallback):      # type: ignore[misc]
    def on_evaluate(self, args, state, control, metrics=None, **kw):
        if not metrics or "eval_loss" not in metrics: return
        ppl = math.exp(min(metrics["eval_loss"], 20))
        _metric("eval/perplexity", ppl, step=state.global_step)
        logger.info("Perplexity: %.4f (step=%d)", ppl, state.global_step)


class HardwareMetricsCallback(TrainerCallback): # type: ignore[misc]
    def __init__(self, log_every_n_steps=25):
        self._n = log_every_n_steps; self._nvml = False; self._handle = None; self._t0 = None
        try:
            import pynvml; pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0); self._nvml = True
        except Exception: pass

    def on_step_begin(self, args, state, control, **kw):
        if state.global_step % self._n == 0: self._t0 = time.perf_counter()

    def on_step_end(self, args, state, control, **kw):
        if state.global_step % self._n != 0: return
        step = state.global_step
        if self._t0:
            elapsed = time.perf_counter() - self._t0
            if elapsed > 0:
                tps = args.per_device_train_batch_size * args.gradient_accumulation_steps / elapsed
                _metric("hw/tokens_per_second", round(tps, 1), step)
            self._t0 = None
        try:
            import psutil
            _metric("hw/cpu_usage_pct", psutil.cpu_percent(), step)
            _metric("hw/ram_used_gb", round(psutil.virtual_memory().used / 1e9, 2), step)
        except Exception: pass
        if self._nvml:
            try:
                import pynvml
                mem  = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                _metric("hw/gpu_memory_used_gb",  round(mem.used / 1e9, 2), step)
                _metric("hw/gpu_utilisation_pct", util.gpu, step)
            except Exception: pass


class GradientMonitorCallback(TrainerCallback): # type: ignore[misc]
    def on_step_end(self, args, state, control, **kw):
        gn = getattr(state, "grad_norm", None)
        if gn is None: return
        gn = float(gn); step = state.global_step
        _metric("train/grad_norm", gn, step)
        if gn > 10.0:
            logger.warning("Gradient explosion: %.4f at step %d", gn, step)
            _metric("train/grad_norm_spike", gn, step)


class CheckpointPathCallback(TrainerCallback): # type: ignore[misc]
    def __init__(self, resume_from_checkpoint, output_dir, save_steps):
        self._resume = resume_from_checkpoint; self._saved = []
        self._output_dir = output_dir; self._save_steps = save_steps

    def on_train_begin(self, args, state, control, **kw):
        if self._resume:
            if not Path(str(self._resume)).exists():
                _param("failure_reason", "checkpoint_path_missing")
                raise FileNotFoundError(f"resume_from_checkpoint='{self._resume}' not found.")
            _param("resumed_from_checkpoint", self._resume)
        else:
            _param("resumed_from_checkpoint", "none_fresh_start")
        _param("checkpoint_save_steps", args.save_steps)

    def on_save(self, args, state, control, **kw):
        step = state.global_step
        ckpt = str(Path(args.output_dir) / f"checkpoint-{step}")
        self._saved.append(ckpt)
        _param(f"checkpoint_saved_step_{step}", ckpt)
        _metric("checkpointing/last_saved_step", step, step)
        logger.info("Checkpoint → %s", ckpt)

    def on_train_end(self, args, state, control, **kw):
        _param("all_checkpoints", ",".join(self._saved))
        _metric("checkpointing/total_checkpoints_saved", len(self._saved))
