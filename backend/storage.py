"""Safe filesystem discovery, preset storage, and experiment history management."""

from __future__ import annotations

import csv
import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
MODELS_ROOT = PROJECT_ROOT / "models" / "qlearning"
RESULTS_ROOT = PROJECT_ROOT / "results"
PHASE5_ROOT = RESULTS_ROOT / "phase5"
TRAINING_ROOT = RESULTS_ROOT / "training"
DIAGNOSTICS_ROOT = RESULTS_ROOT / "diagnostics"

WEB_RESULTS_ROOT = RESULTS_ROOT / "web"
WEB_CONFIGS_DIR = WEB_RESULTS_ROOT / "configs"
WEB_EXPERIMENTS_DIR = WEB_RESULTS_ROOT / "experiments"
WEB_OPTIMIZATIONS_DIR = WEB_RESULTS_ROOT / "optimizations"
WEB_COMPARISONS_DIR = WEB_RESULTS_ROOT / "comparisons"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _ensure_web_dirs() -> None:
    for d in (
        WEB_CONFIGS_DIR,
        WEB_EXPERIMENTS_DIR,
        WEB_OPTIMIZATIONS_DIR,
        WEB_COMPARISONS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def _validate_safe_id(value: str, label: str = "id") -> str:
    if not value or not _SAFE_ID_RE.match(value) or ".." in value:
        raise ValueError(f"Invalid {label}: '{value}'.")
    return value


# @flows FileSystem -> BackendAPI via PathScan -- "Discovers validated dataset directories under dataset/"
# @handles internal on DatasetRegistry -- "Prevents arbitrary path traversal"
def discover_datasets() -> List[Dict[str, Any]]:
    """Scans the local dataset/ tree for Bitbrains CSV trace directories."""
    datasets: List[Dict[str, Any]] = []
    if not DATASET_ROOT.exists():
        return datasets

    # Find leaf directories containing .csv files
    seen_dirs = set()
    for csv_path in DATASET_ROOT.rglob("*.csv"):
        parent = csv_path.parent
        if parent in seen_dirs:
            continue
        seen_dirs.add(parent)

    for folder in sorted(seen_dirs):
        rel = folder.relative_to(PROJECT_ROOT).as_posix()
        ds_id = folder.relative_to(DATASET_ROOT).as_posix().replace("/", "_").replace("-", "_").lower()
        trace_files = [p for p in folder.glob("*.csv") if p.is_file()]
        datasets.append({
            "id": ds_id,
            "label": rel,
            "relative_path": rel,
            "trace_count": len(trace_files),
            "sample_interval_minutes": 5.0,
        })
    return datasets


def resolve_dataset_path(dataset_id: str) -> Path:
    """Resolves a safe dataset_id back to a verified path under dataset/."""
    for ds in discover_datasets():
        if ds["id"] == dataset_id or ds["relative_path"] == dataset_id:
            candidate = (PROJECT_ROOT / ds["relative_path"]).resolve()
            if DATASET_ROOT.resolve() in candidate.parents or candidate == DATASET_ROOT.resolve():
                return candidate
    raise ValueError(f"Unknown or unavailable dataset_id: '{dataset_id}'.")


# @flows FileSystem -> BackendAPI via JSON -- "Reads checkpoint metadata safely from models/qlearning"
# @handles internal on CheckpointRegistry -- "Exposes read-only Q-table descriptors without arbitrary paths"
def discover_checkpoints() -> List[Dict[str, Any]]:
    """Lists existing Q-table checkpoints under models/qlearning with schema compatibility metadata."""
    checkpoints: List[Dict[str, Any]] = []
    if not MODELS_ROOT.exists():
        return checkpoints

    for p in sorted(MODELS_ROOT.rglob("*.json")):
        if "_backup_" in p.stem or p.name.startswith("_verify"):
            continue
        rel = p.relative_to(MODELS_ROOT).as_posix()
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or "entries" not in data:
            continue

        version = str(data.get("version", "1.0"))
        feature_set = data.get("feature_set", "cpu_ram")
        state_dim = data.get("state_dim", len(data.get("entries", [{}])[0].get("state", [])) if data.get("entries") else 6)
        meta = data.get("training_metadata", {}) or {}
        hp = data.get("hyperparameters", {}) or {}
        num_entries = int(data.get("num_entries", len(data.get("entries", []))))

        checkpoints.append({
            "id": rel,
            "name": p.stem,
            "relative_path": f"models/qlearning/{rel}",
            "version": version,
            "compatible_v2": version == "2.0",
            "feature_set": feature_set,
            "state_dim": state_dim,
            "state_schema": data.get("state_schema"),
            "num_entries": num_entries,
            "hyperparameters": hp,
            "state_config": data.get("state_config"),
            "training_episodes": meta.get("total_episodes"),
            "source_group": "phase5" if "phase5" in rel else ("progressive" if "progressive" in rel else "root"),
            "size_kb": round(p.stat().st_size / 1024.0, 1),
        })

    return checkpoints


def resolve_checkpoint_path(checkpoint_id: str) -> Path:
    """Resolves a safe checkpoint ID inside models/qlearning/ or results/web/."""
    # Allow checkpoint_id from models/qlearning/
    norm = checkpoint_id.replace("\\", "/").lstrip("/")
    if norm.startswith("models/qlearning/"):
        norm = norm[len("models/qlearning/"):]

    candidate_models = (MODELS_ROOT / norm).resolve()
    if (
        MODELS_ROOT.resolve() in candidate_models.parents
        and candidate_models.exists()
        and candidate_models.is_file()
        and candidate_models.suffix == ".json"
    ):
        return candidate_models

    # Also allow referencing a checkpoint produced inside results/web/
    if norm.startswith("results/web/"):
        rel_web = norm[len("results/web/"):]
        candidate_web = (WEB_RESULTS_ROOT / rel_web).resolve()
        if (
            WEB_RESULTS_ROOT.resolve() in candidate_web.parents
            and candidate_web.exists()
            and candidate_web.is_file()
            and candidate_web.suffix == ".json"
        ):
            return candidate_web

    raise ValueError(f"Unknown or incompatible checkpoint_id: '{checkpoint_id}'.")


def list_presets() -> List[Dict[str, Any]]:
    _ensure_web_dirs()
    presets: List[Dict[str, Any]] = []
    for p in sorted(WEB_CONFIGS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            presets.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return presets


def save_preset(name: str, description: str, config: Dict[str, Any]) -> Dict[str, Any]:
    _ensure_web_dirs()
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower() or "preset"
    preset_id = f"{slug}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    payload = {
        "id": preset_id,
        "name": name.strip(),
        "description": description or "",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": config,
    }
    target = WEB_CONFIGS_DIR / f"{preset_id}.json"
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def delete_preset(preset_id: str) -> bool:
    _ensure_web_dirs()
    safe_id = _validate_safe_id(preset_id, "preset_id")
    target = (WEB_CONFIGS_DIR / f"{safe_id}.json").resolve()
    if WEB_CONFIGS_DIR.resolve() not in target.parents:
        raise ValueError("Invalid preset path.")
    if target.exists():
        target.unlink()
        return True
    return False


def make_experiment_id(prefix: str = "exp") -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    short = uuid.uuid4().hex[:6]
    return f"{prefix}_{ts}_{short}"


# @flows BackendRunner -> FileSystem via JSON -- "Persists isolated experiment output without overwriting prior runs"
# @handles internal on ExperimentStorage -- "Uses unique experiment directories"
def save_experiment_result(exp_id: str, result_payload: Dict[str, Any]) -> Path:
    _ensure_web_dirs()
    safe_id = _validate_safe_id(exp_id, "exp_id")
    exp_dir = WEB_EXPERIMENTS_DIR / safe_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    out_file = exp_dir / "result.json"
    out_file.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    return out_file


def load_experiment_result(exp_id: str) -> Optional[Dict[str, Any]]:
    _ensure_web_dirs()
    safe_id = _validate_safe_id(exp_id, "exp_id")
    target = (WEB_EXPERIMENTS_DIR / safe_id / "result.json").resolve()
    if WEB_EXPERIMENTS_DIR.resolve() not in target.parents or not target.exists():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def save_optimization_result(opt_id: str, payload: Dict[str, Any]) -> Path:
    _ensure_web_dirs()
    safe_id = _validate_safe_id(opt_id, "opt_id")
    opt_dir = WEB_OPTIMIZATIONS_DIR / safe_id
    opt_dir.mkdir(parents=True, exist_ok=True)
    out_file = opt_dir / "optimization.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_file


def load_optimization_result(opt_id: str) -> Optional[Dict[str, Any]]:
    _ensure_web_dirs()
    safe_id = _validate_safe_id(opt_id, "opt_id")
    target = (WEB_OPTIMIZATIONS_DIR / safe_id / "optimization.json").resolve()
    if WEB_OPTIMIZATIONS_DIR.resolve() not in target.parents or not target.exists():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def list_optimizations() -> List[Dict[str, Any]]:
    _ensure_web_dirs()
    items: List[Dict[str, Any]] = []
    for p in sorted(WEB_OPTIMIZATIONS_DIR.glob("*/optimization.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            items.append({
                "opt_id": data.get("opt_id", p.parent.name),
                "name": data.get("name"),
                "status": data.get("status"),
                "created_at": data.get("created_at"),
                "search_strategy": data.get("request", {}).get("search_strategy"),
                "algorithm": data.get("request", {}).get("algorithm"),
                "objectives": data.get("request", {}).get("objectives", []),
                "total_trials": data.get("total_trials", 0),
                "completed_trials": data.get("completed_trials", 0),
                "pareto_count": len(data.get("pareto_ids", [])),
            })
        except Exception:
            continue
    return items


def load_phase5_historical_benchmarks() -> Dict[str, Any]:
    """Reads actual Phase 5 benchmark CSV/JSON artifacts without synthesizing data."""
    pilot_rows: List[Dict[str, Any]] = []
    c1_rows: List[Dict[str, Any]] = []
    c2_rows: List[Dict[str, Any]] = []
    sanity_history: List[Dict[str, Any]] = []

    pilot_csv = PHASE5_ROOT / "pilot" / "checkpoint_comparison.csv"
    if pilot_csv.exists():
        with pilot_csv.open("r", encoding="utf-8") as f:
            pilot_rows = list(csv.DictReader(f))

    c1_csv = PHASE5_ROOT / "hyperparameter_tuning" / "comparison" / "validation_seed_comparison.csv"
    if c1_csv.exists():
        with c1_csv.open("r", encoding="utf-8") as f:
            c1_rows = list(csv.DictReader(f))

    c2_csv = PHASE5_ROOT / "hyperparameter_tuning" / "comparison" / "c2_validation_seed_comparison.csv"
    if c2_csv.exists():
        with c2_csv.open("r", encoding="utf-8") as f:
            c2_rows = list(csv.DictReader(f))

    sanity_csv = PHASE5_ROOT / "sanity" / "training_history.csv"
    if sanity_csv.exists():
        with sanity_csv.open("r", encoding="utf-8") as f:
            sanity_history = list(csv.DictReader(f))

    # Summarize diagnostic CSVs if available
    diagnostics_summary: List[Dict[str, Any]] = []
    if DIAGNOSTICS_ROOT.exists():
        for diag_csv in sorted(DIAGNOSTICS_ROOT.glob("*_rejection_diagnostics.csv")):
            with diag_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if not rows:
                continue
            algo = rows[0].get("placement_algorithm", diag_csv.stem)
            fs = rows[0].get("feature_set", "cpu_ram_disk")
            frag = sum(int(r.get("fragmentation_indicator", 0) or 0) for r in rows)
            exhaust = sum(int(r.get("aggregate_exhaustion_indicator", 0) or 0) for r in rows)
            cat_counts: Dict[str, int] = {}
            for r in rows:
                c = r.get("rejection_category", "Unknown")
                cat_counts[c] = cat_counts.get(c, 0) + 1
            diagnostics_summary.append({
                "source_file": diag_csv.name,
                "algorithm": algo,
                "feature_set": fs,
                "total_rejections": len(rows),
                "fragmentation_rejections": frag,
                "aggregate_exhaustion_rejections": exhaust,
                "category_counts": cat_counts,
            })

    return {
        "pilot_checkpoint_comparison": pilot_rows,
        "tuning_c1_learning_rate": c1_rows,
        "tuning_c2_discount_factor": c2_rows,
        "sanity_training_history": sanity_history,
        "diagnostics_summary": diagnostics_summary,
    }


def list_all_history() -> List[Dict[str, Any]]:
    """Returns unified history entries from web experiments, Phase 5 evaluations, and training CSVs."""
    _ensure_web_dirs()
    entries: List[Dict[str, Any]] = []

    # 1. Dashboard-executed experiments
    for p in sorted(WEB_EXPERIMENTS_DIR.glob("*/result.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            cfg = data.get("config", {})
            summary = data.get("summary", {})
            entries.append({
                "id": data.get("exp_id", p.parent.name),
                "name": data.get("name") or f"{cfg.get('algorithm', 'sim')} ({cfg.get('feature_set', 'cpu_ram')})",
                "source_type": data.get("source_type", "dashboard_run"),
                "phase_mode": data.get("phase_mode", "evaluation"),
                "created_at": data.get("created_at"),
                "status": data.get("status", "completed"),
                "dataset_id": cfg.get("dataset_id"),
                "max_vms": cfg.get("max_vms"),
                "steps": cfg.get("steps"),
                "racks": cfg.get("racks"),
                "hosts_per_rack": cfg.get("hosts_per_rack"),
                "algorithm": cfg.get("algorithm"),
                "feature_set": cfg.get("feature_set"),
                "seed": cfg.get("seed"),
                "checkpoint_ref": data.get("checkpoint_ref"),
                "execution_time_s": data.get("execution_time_s"),
                "summary": summary,
                "reopenable": True,
            })
        except Exception:
            continue

    # 2. Historical Phase 5 pilot evaluation JSONs (read-only)
    pilot_dir = PHASE5_ROOT / "pilot"
    if pilot_dir.exists():
        for p in sorted(pilot_dir.glob("eval_ep*_metrics.json")):
            try:
                summary = json.loads(p.read_text(encoding="utf-8"))
                ep = summary.get("checkpoint_episode")
                entries.append({
                    "id": f"phase5_pilot_{p.stem}",
                    "name": f"Phase 5 Pilot Checkpoint Ep {ep} (Greedy Eval)",
                    "source_type": "historical_phase5",
                    "phase_mode": "evaluation",
                    "created_at": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
                    "status": "completed",
                    "dataset_id": "bitbrains_faststorage_2013_8",
                    "max_vms": summary.get("total_arrived_vms", 1250),
                    "steps": summary.get("total_steps", 1000),
                    "racks": 50,
                    "hosts_per_rack": 4,
                    "algorithm": "q_learning",
                    "feature_set": "cpu_ram_disk",
                    "seed": 42,
                    "checkpoint_ref": f"models/qlearning/phase5/pilot/checkpoint_ep{ep}.json",
                    "execution_time_s": summary.get("eval_time_s"),
                    "summary": summary,
                    "reopenable": False,
                })
            except Exception:
                continue

    return entries
