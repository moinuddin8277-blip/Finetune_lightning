"""
src/data/long_cot.py — Long Chain-of-Thought augmentation
Augments 25% of DAX and MQuery samples with step-by-step reasoning traces.
Based on X-Coder finding: +17.2pp improvement from long-CoT vs short-CoT.
"""
from __future__ import annotations
import json, logging, random, re
from pathlib import Path

logger = logging.getLogger(__name__)

_DAX_COT = """<|thinking|>
Let me analyse this DAX requirement step by step.

Step 1 — What is being calculated: {task}
Step 2 — Required DAX functions: {funcs}
Step 3 — Table/column references: {refs}
Step 4 — Edge cases: division-by-zero → DIVIDE(...,BLANK()), missing period → ISBLANK()
Step 5 — Apply VAR...RETURN pattern for readability and performance.
<|/thinking|>

"""

_MQ_COT = """<|thinking|>
Let me plan this M-Query transformation step by step.

Step 1 — Source type: {source}
Step 2 — Transformation steps: {steps}
Step 3 — Error handling: try...otherwise, return empty table on failure
Step 4 — Structure: let...in with descriptive step names
<|/thinking|>

"""


def _dax_cot(rec: dict) -> str:
    output = rec.get("output", "")
    funcs = ", ".join(sorted({f.upper() for f in re.findall(r'\b([A-Z][A-Z0-9_]{1,})\s*\(', output.upper())}[:6])) or "CALCULATE, SUM"
    refs = ", ".join(f"{t}[{c}]" for t, c in re.findall(r"(\w+)\[([^\]]+)\]", output)[:4]) or "Sales[Amount]"
    return _DAX_COT.format(task=(rec.get("instruction", "")[:100] or "compute DAX measure"),
                           funcs=funcs, refs=refs)


def _mq_cot(rec: dict) -> str:
    output = rec.get("output", "")
    source = ("Web.Contents()" if "Web.Contents" in output else
              "Csv.Document()" if "Csv" in output else "Power Query table")
    steps = " → ".join(re.findall(r'^\s*(\w+)\s*=', output, re.MULTILINE)[:5]) or "Source → Transform → Output"
    return _MQ_COT.format(source=source, steps=steps)


def augment_with_long_cot(records: list[dict], fraction: float = 0.25, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    dax_mq = [r for r in records if r.get("task_type") in ("dax", "mquery")]
    other  = [r for r in records if r.get("task_type") not in ("dax", "mquery")]
    to_aug = rng.sample(dax_mq, min(int(len(dax_mq) * fraction), len(dax_mq)))
    augmented = []
    for rec in to_aug:
        aug = dict(rec)
        task_type = rec.get("task_type", "dax")
        cot = _dax_cot(rec) if task_type == "dax" else _mq_cot(rec)
        if "messages" in aug:
            msgs = list(aug["messages"])
            ai_idx = next((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), None)
            if ai_idx is not None:
                msgs[ai_idx] = {"role": "assistant", "content": cot + msgs[ai_idx].get("content", "")}
                aug["messages"] = msgs
        else:
            aug["output"] = cot + aug.get("output", "")
        aug["_long_cot"] = True
        augmented.append(aug)

    result = records + augmented
    logger.info("Long-CoT: %d/%d DAX+MQuery augmented (%.0f%%)",
                len(augmented), len(dax_mq), fraction * 100)
    return result


def augment_jsonl_files(input_paths: dict[str, str], output_dir: str,
                        fraction: float = 0.25, seed: int = 42) -> dict[str, str]:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}
    for feat, path in input_paths.items():
        if feat not in ("dax", "mquery"):
            result[feat] = path; continue
        records = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try: records.append(json.loads(line))
                    except json.JSONDecodeError: pass
        augmented = augment_with_long_cot(records, fraction=fraction, seed=seed)
        out_path = Path(output_dir) / f"{feat}_cot.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in augmented:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        result[feat] = str(out_path)
        logger.info("Long-CoT: %s → %d records (was %d)", feat, len(augmented), len(records))
    return result
