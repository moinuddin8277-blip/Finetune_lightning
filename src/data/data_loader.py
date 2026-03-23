"""
src/data/data_loader.py
────────────────────────
Unified data loader. Mode is set by data.mode in training_config.yaml.

  mode: "local"  → reads from cloned repos on LightningAI (fast, no API)
  mode: "github" → downloads from GitHub API directly (production)

Data sources:
  Repo 1: https://github.com/Vsravanthi02/pbi_dataset
          → dax/, mquery/, tables/, visuals/ (nested under pipeline_output/repo_XXXXX/)
  Repo 2: https://github.com/moinuddin8277-blip/Schemas.git
          → schemas/: d3.jsonl, dax_&_svg.jsonl, python.jsonl, r.jsonl, vega.jsonl, vegalite.jsonl
          → Schema_pdfs/: D3/, Dax_Svg/, Python/, R/, Vega/, Vegalite/ subfolders
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path

logger = logging.getLogger(__name__)

SCHEMA_TASK_MAP = {
    "d3":        "d3_generation",
    "dax_&_svg": "dax_svg_generation",
    "python":    "python_chart_generation",
    "r":         "r_chart_generation",
    "vega":      "vega_generation",
    "vegalite":  "vegalite_generation",
}


# ── Local mode ────────────────────────────────────────────────────────────────

def _load_pbi_local(pbi_dir: str, raw_dir: str) -> dict[str, str]:
    """Flatten nested repo_XXXXX/dax/*.jsonl structure into flat files."""
    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}
    pbi_path = Path(pbi_dir)

    if not pbi_path.exists():
        logger.error(
            "PBI dataset not found: %s\n"
            "Clone with: git clone https://github.com/Vsravanthi02/pbi_dataset <path>\n"
            "Then set data.local_paths.pbi_dataset_dir in training_config.yaml", pbi_dir)
        return result

    for feature in ("dax", "mquery", "tables", "visuals"):
        out_path = Path(raw_dir) / f"{feature}.jsonl"
        count = 0
        with open(out_path, "w", encoding="utf-8") as out_f:
            for jsonl_file in sorted(pbi_path.rglob("*.jsonl")):
                parts_lower = [p.lower() for p in jsonl_file.parts]
                if not any(feature in p for p in parts_lower):
                    continue
                try:
                    with open(jsonl_file, encoding="utf-8", errors="replace") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                rec = json.loads(line)
                                if isinstance(rec, dict):
                                    rec.setdefault("_source", feature)
                                    rec.setdefault("task_type", feature)
                                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                count += 1
                            except json.JSONDecodeError:
                                pass
                except Exception as e:
                    logger.warning("Could not read %s: %s", jsonl_file, e)

        if count > 0:
            result[feature] = str(out_path)
            logger.info("  ✓ %-10s → %6d records", feature, count)
        else:
            logger.warning("  ✗ %-10s → 0 records found under %s", feature, pbi_dir)

    return result


def _load_schemas_local(schemas_dir: str, raw_dir: str) -> dict[str, str]:
    """Load schema JSONL files from Schemas repo."""
    schemas_path = Path(schemas_dir)
    if not schemas_path.exists():
        logger.error(
            "Schemas dir not found: %s\n"
            "Clone: git clone https://github.com/moinuddin8277-blip/Schemas.git <path>\n"
            "Set data.local_paths.schemas_jsonl_dir in training_config.yaml", schemas_dir)
        return {}

    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}

    for jsonl_file in sorted(schemas_path.glob("*.jsonl")):
        stem = jsonl_file.stem
        task = SCHEMA_TASK_MAP.get(stem, f"schema_{stem}")
        out_name = f"schema_{stem.replace('&', 'and').replace(' ', '_')}.jsonl"
        out_path = Path(raw_dir) / out_name
        count = 0

        with open(jsonl_file, encoding="utf-8", errors="replace") as f_in, \
             open(out_path, "w", encoding="utf-8") as f_out:
            for line in f_in:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                recs = _normalise_schema_record(rec, task, stem)
                if recs is None:
                    continue
                for r in (recs if isinstance(recs, list) else [recs]):
                    f_out.write(json.dumps(r, ensure_ascii=False) + "\n")
                    count += 1

        if count > 0:
            result[task] = str(out_path)
            logger.info("  ✓ schema/%-20s → %4d records", stem, count)

    return result


def _normalise_schema_record(rec: dict, task_type: str, source_file: str):
    """Normalise any schema JSONL record into flat instruction/input/output."""
    if "instruction" in rec and "output" in rec:
        return {"instruction": str(rec.get("instruction", "")).strip(),
                "input": str(rec.get("input", "")).strip(),
                "output": str(rec.get("output", "")).strip(),
                "task_type": task_type, "_source": source_file}
    if "messages" in rec:
        msgs = rec["messages"]
        if isinstance(msgs, list) and len(msgs) >= 2:
            return {"messages": msgs, "task_type": task_type, "_source": source_file}
    if "examples" in rec:
        results = []
        for ex in rec.get("examples", []):
            code = ex.get("python_code") or ex.get("r_code") or ""
            if not code:
                continue
            results.append({"instruction": ex.get("instruction", "").strip(),
                             "input": json.dumps(ex.get("input_schema", {})),
                             "output": code, "task_type": task_type,
                             "_source": source_file})
        return results if results else None
    return None


def _load_schema_pdfs_local(pdfs_dir: str, docs_dir: str) -> None:
    """Copy schema PDFs into docs_dir."""
    pdfs_path = Path(pdfs_dir)
    if not pdfs_path.exists():
        logger.warning(
            "Schema PDFs dir not found: %s\n"
            "Set data.local_paths.schema_pdfs_dir in training_config.yaml", pdfs_dir)
        return
    Path(docs_dir).mkdir(parents=True, exist_ok=True)
    for pdf_file in sorted(pdfs_path.rglob("*.pdf")):
        dest = Path(docs_dir) / pdf_file.name
        if not dest.exists():
            shutil.copy2(pdf_file, dest)
        logger.info("  ✓ PDF: %s", pdf_file.name)


# ── GitHub mode ───────────────────────────────────────────────────────────────

def _github_flatten(repo_url: str, branch: str, base_path: str,
                    raw_dir: str, feature_map: dict | None,
                    github_token: str = "") -> dict[str, str]:
    """Download .jsonl files from GitHub repo recursively."""
    import requests
    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    headers = {"Accept": "application/vnd.github+json"}
    if github_token:
        headers["Authorization"] = f"token {github_token}"

    parts = repo_url.rstrip("/").replace("https://github.com/", "").replace(".git", "").split("/")
    owner, repo = parts[0], parts[1]
    api_base = f"https://api.github.com/repos/{owner}/{repo}"
    raw_base = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}"

    for attempt in range(3):
        resp = requests.get(f"{api_base}/git/trees/{branch}",
                            headers=headers, params={"recursive": "1"}, timeout=30)
        if resp.status_code == 403 and "rate limit" in resp.text.lower():
            time.sleep(60 * (attempt + 1)); continue
        resp.raise_for_status(); break

    tree = resp.json()
    all_paths = [item["path"] for item in tree.get("tree", [])
                 if item.get("type") == "blob"
                 and item["path"].lower().endswith(".jsonl")
                 and (not base_path or item["path"].startswith(base_path))]

    buckets: dict[str, list] = {}
    for path in all_paths:
        classified = False
        if feature_map:
            for part in path.lower().split("/"):
                for key, feat in feature_map.items():
                    if key in part:
                        buckets.setdefault(feat, []).append(path)
                        classified = True; break
                if classified: break
        if not classified:
            stem = Path(path).stem
            task = SCHEMA_TASK_MAP.get(stem)
            if task:
                buckets.setdefault(task, []).append(path)

    result: dict[str, str] = {}
    for feat, paths in buckets.items():
        out_path = Path(raw_dir) / f"{feat}.jsonl"
        count = 0
        with open(out_path, "w", encoding="utf-8") as out_f:
            for repo_path in paths:
                try:
                    r = requests.get(f"{raw_base}/{repo_path}",
                                     headers=headers, timeout=60)
                    r.raise_for_status()
                    for line in r.text.splitlines():
                        line = line.strip()
                        if not line: continue
                        try:
                            rec = json.loads(line)
                            if isinstance(rec, dict):
                                rec.setdefault("_source", feat)
                                rec.setdefault("task_type", feat)
                            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            count += 1
                        except json.JSONDecodeError:
                            pass
                    time.sleep(0.1)
                except Exception as e:
                    logger.warning("Failed to fetch %s: %s", repo_path, e)
        if count > 0:
            result[feat] = str(out_path)
            logger.info("  ✓ %-25s → %5d records", feat, count)
    return result


# ── Main entry ────────────────────────────────────────────────────────────────

def load_all_data(cfg: dict) -> dict[str, str]:
    """
    Load all data based on cfg['data']['mode'].
    Returns {feature_name: jsonl_path} for all features.
    Both modes return the same dict format.
    """
    import mlflow
    data_cfg = cfg.get("data", {})
    mode = data_cfg.get("mode", "local")
    local_paths = data_cfg.get("local_paths", {})
    raw_dir = local_paths.get("raw_dir", "data/raw")
    docs_dir = local_paths.get("docs_dir", "data/docs")
    github_token = os.environ.get("GITHUB_TOKEN", "")

    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    Path(docs_dir).mkdir(parents=True, exist_ok=True)
    all_paths: dict[str, str] = {}

    if mode == "local":
        logger.info("Data mode: LOCAL (cloned repos)")

        pbi_dir = local_paths.get("pbi_dataset_dir", "")
        if pbi_dir:
            logger.info("Loading PBI dataset from: %s", pbi_dir)
            all_paths.update(_load_pbi_local(pbi_dir, raw_dir))
        else:
            logger.error("data.local_paths.pbi_dataset_dir not set in training_config.yaml")

        schemas_dir = local_paths.get("schemas_jsonl_dir", "")
        if schemas_dir:
            logger.info("Loading schema JSONL from: %s", schemas_dir)
            all_paths.update(_load_schemas_local(schemas_dir, raw_dir))
        else:
            logger.warning("data.local_paths.schemas_jsonl_dir not set — schemas skipped")

        pdfs_dir = local_paths.get("schema_pdfs_dir", "")
        if pdfs_dir:
            _load_schema_pdfs_local(pdfs_dir, docs_dir)

    elif mode == "github":
        logger.info("Data mode: GITHUB (API)")
        gh_cfg = data_cfg.get("github_paths", {})

        pbi_gh = gh_cfg.get("pbi_dataset", {})
        if pbi_gh:
            all_paths.update(_github_flatten(
                repo_url=pbi_gh["repo_url"], branch=pbi_gh.get("branch", "main"),
                base_path=pbi_gh.get("base_path", ""), raw_dir=raw_dir,
                feature_map={"dax": "dax", "mquery": "mquery",
                             "tables": "tables", "visuals": "visuals"},
                github_token=github_token))

        schemas_gh = gh_cfg.get("schemas", {})
        if schemas_gh:
            all_paths.update(_github_flatten(
                repo_url=schemas_gh["repo_url"], branch=schemas_gh.get("branch", "main"),
                base_path=schemas_gh.get("schemas_subfolder", "schemas"),
                raw_dir=raw_dir, feature_map=None, github_token=github_token))
    else:
        raise ValueError(f"Unknown data.mode: '{mode}'. Use 'local' or 'github'")

    if not all_paths:
        raise FileNotFoundError(
            f"No data loaded (mode='{mode}'). "
            "Check data.local_paths paths in training_config.yaml or clone the repos.")

    try:
        mlflow.log_param("data_mode", mode)
        for k, v in all_paths.items():
            c = sum(1 for _ in open(v, encoding="utf-8"))
            mlflow.log_metric(f"data/{k}_records", c)
    except Exception:
        pass

    logger.info("Total data sources loaded: %d", len(all_paths))
    return all_paths
