"""FastAPI REST API server for the ThermoPlace Interactive Simulation & Optimization Platform."""

from __future__ import annotations

from typing import Any, Dict
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.optimizer import OptimizationJobManager
from backend.runner import SimulationJobManager
from backend.schemas import (
    ComparisonRequest,
    OptimizationSearchRequest,
    SavePresetRequest,
    SimulationRequest,
)
from backend.storage import (
    PROJECT_ROOT,
    delete_preset,
    discover_checkpoints,
    discover_datasets,
    list_all_history,
    list_optimizations,
    list_presets,
    load_experiment_result,
    load_optimization_result,
    load_phase5_historical_benchmarks,
    resolve_checkpoint_path,
    resolve_dataset_path,
    save_preset,
)

app = FastAPI(
    title="ThermoPlace Control Room API",
    version="1.0.0",
    description="Interactive data center simulation, thermal/power visualization, and Optimization Lab API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sim_manager = SimulationJobManager(max_workers=2)
opt_manager = OptimizationJobManager(max_workers=1)


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {"status": "ok", "service": "ThermoPlace API"}


# @flows Frontend -> BackendAPI via HTTP -- "Fetches validated datasets, checkpoints, and default bounds"
# @handles internal on BackendAPI -- "Exposes read-only engine capabilities without exposing arbitrary FS paths"
@app.get("/api/meta")
def get_metadata() -> Dict[str, Any]:
    """Returns discovered datasets, Q-table checkpoints, algorithms, and default config."""
    datasets = discover_datasets()
    checkpoints = discover_checkpoints()
    default_req = SimulationRequest()
    return {
        "datasets": datasets,
        "checkpoints": checkpoints,
        "algorithms": [
            {
                "id": "first_fit",
                "label": "First Fit",
                "description": "Greedy sequential placement onto the first host satisfying capacity constraints.",
            },
            {
                "id": "random_feasible",
                "label": "Random Feasible Placement",
                "description": "Uniformly random placement among capacity-feasible physical hosts (seeded).",
            },
            {
                "id": "q_learning",
                "label": "Q-Learning",
                "description": "Tabular RL placement optimizing thermal balance, hotspots, energy, and resource fit.",
            },
        ],
        "feature_sets": [
            {"id": "cpu_ram", "label": "CPU + RAM (6-dim state)"},
            {"id": "cpu_ram_disk_read", "label": "CPU + RAM + Disk Read (8-dim state)"},
            {"id": "cpu_ram_disk_write", "label": "CPU + RAM + Disk Write (8-dim state)"},
            {"id": "cpu_ram_disk", "label": "CPU + RAM + Combined Disk I/O (8-dim state)"},
        ],
        "objectives": [
            {"id": "energy_kwh", "label": "Minimize Energy Consumption (kWh)", "unit": "kWh"},
            {"id": "thermal_imbalance", "label": "Minimize Thermal Imbalance (sigma_T)", "unit": "°C"},
            {"id": "hotspot_events", "label": "Minimize Hotspot Violations", "unit": "events"},
            {"id": "rejection_rate", "label": "Minimize VM Rejection Rate", "unit": "ratio"},
            {"id": "resource_balance", "label": "Balance CPU / RAM / Disk Utilization", "unit": "std"},
        ],
        "default_config": default_req.model_dump(),
        "limitations": {
            "pue_supported": False,
            "pue_reason": "Simulator models IT host power (idle_power_w to max_power_w); cooling/chiller facility power is not modeled.",
            "cfd_supported": False,
            "thermal_reason": "Host temperatures are simulated estimates from an analytical lumped RC thermal + linear rack recirculation model.",
        },
    }


@app.get("/api/configs")
def get_saved_configs() -> Dict[str, Any]:
    return {"presets": list_presets()}


# @flows Frontend -> ConfigStore via JSON -- "Validates and persists named simulation presets"
# @handles internal on ConfigStore -- "Saves validated configuration JSON safely"
@app.post("/api/configs")
def create_saved_config(req: SavePresetRequest) -> Dict[str, Any]:
    try:
        resolve_dataset_path(req.config.dataset_id)
        if req.config.checkpoint_id:
            resolve_checkpoint_path(req.config.checkpoint_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    preset = save_preset(req.name, req.description or "", req.config.model_dump())
    return {"preset": preset}


@app.delete("/api/configs/{preset_id}")
def remove_saved_config(preset_id: str) -> Dict[str, Any]:
    try:
        removed = delete_preset(preset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not removed:
        raise HTTPException(status_code=404, detail=f"Preset '{preset_id}' not found.")
    return {"deleted": True, "preset_id": preset_id}


# @flows Frontend -> SimulationJobManager via HTTP -- "Validates configuration and queues async simulation"
# @handles internal on SimulationJobManager -- "Validates dataset and checkpoint references before execution"
@app.post("/api/simulations")
def start_simulation(req: SimulationRequest) -> Dict[str, Any]:
    try:
        resolve_dataset_path(req.dataset_id)
        if req.checkpoint_id:
            resolve_checkpoint_path(req.checkpoint_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    job = sim_manager.submit_simulation(req)
    return job


@app.get("/api/simulations/{job_id}")
def get_simulation_status(job_id: str) -> Dict[str, Any]:
    job = sim_manager.get_job(job_id)
    if job is None:
        # Also allow retrieving persisted run from disk if server restarted
        saved = load_experiment_result(job_id)
        if saved is not None:
            return {
                "job_id": job_id,
                "kind": "simulation",
                "status": "completed",
                "phase": "completed",
                "progress": 1.0,
                "result": saved,
            }
        raise HTTPException(status_code=404, detail=f"Simulation job '{job_id}' not found.")
    return job


@app.post("/api/simulations/{job_id}/cancel")
def cancel_simulation(job_id: str) -> Dict[str, Any]:
    job = sim_manager.cancel_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Simulation job '{job_id}' not found.")
    return job


# @flows Frontend -> ComparisonRunner via HTTP -- "Queues synchronized 3-way algorithm comparison"
# @handles internal on ComparisonRunner -- "Runs identical workloads across First Fit, Random Feasible, Q-Learning"
@app.post("/api/comparisons/run")
def start_comparison(req: ComparisonRequest) -> Dict[str, Any]:
    try:
        resolve_dataset_path(req.base_config.dataset_id)
        if req.checkpoint_id:
            resolve_checkpoint_path(req.checkpoint_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return sim_manager.submit_comparison(req)


# @flows Frontend -> OptimizationJobManager via HTTP -- "Queues bounded parameter optimization search"
# @handles internal on OptimizationJobManager -- "Enforces train/eval seed separation and config cap"
@app.post("/api/optimizations")
def start_optimization(req: OptimizationSearchRequest) -> Dict[str, Any]:
    try:
        resolve_dataset_path(req.base_config.dataset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return opt_manager.submit_optimization(req)


@app.get("/api/optimizations")
def get_optimizations() -> Dict[str, Any]:
    return {"optimizations": list_optimizations()}


@app.get("/api/optimizations/{opt_id}")
def get_optimization_status(opt_id: str) -> Dict[str, Any]:
    job = opt_manager.get_job(opt_id)
    if job is not None:
        return job
    try:
        saved = load_optimization_result(opt_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if saved is None:
        raise HTTPException(status_code=404, detail=f"Optimization job '{opt_id}' not found.")
    return saved


@app.post("/api/optimizations/{opt_id}/cancel")
def cancel_optimization(opt_id: str) -> Dict[str, Any]:
    job = opt_manager.cancel_job(opt_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Optimization job '{opt_id}' not found.")
    return job


@app.get("/api/history")
def get_history() -> Dict[str, Any]:
    return {"experiments": list_all_history()}


@app.get("/api/history/{exp_id}")
def get_history_detail(exp_id: str) -> Dict[str, Any]:
    try:
        result = load_experiment_result(exp_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if result is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found or not reopenable.")
    return result


@app.get("/api/phase5/summary")
def get_phase5_summary() -> Dict[str, Any]:
    return load_phase5_historical_benchmarks()


# Serve production build if frontend/dist exists
_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"
if _DIST_DIR.exists() and _DIST_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(_DIST_DIR), html=True), name="frontend")
