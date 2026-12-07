"""Backend simulation execution engine and async job manager for ThermoPlace.

Wraps the existing ThermoPlace Python simulation modules directly without
duplicating physics, placement, or reinforcement learning logic.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import numpy as np

from src.bitbrains_loader import BitbrainsLoader
from src.datacenter import DataCenter
from src.dataset_loader import VMTrace
from src.metrics import MetricsCollector
from src.placement.first_fit import FirstFitPlacement
from src.placement.random_feasible import RandomFeasiblePlacement
from src.qlearning.agent import QLearningPlacementAgent, StateDiscretizerConfig
from src.qlearning.reward import RewardConfig
from src.qlearning.strategy import QLearningSimulatorStrategy
from src.qlearning.trainer import QLearningTrainer, TrainingConfig
from src.simulator import Simulator
from src.thermal import ThermalConfig, ThermalModel
from src.workload import TraceWorkloadGenerator

from backend.schemas import ComparisonRequest, SimulationRequest
from backend.storage import (
    MODELS_ROOT,
    WEB_EXPERIMENTS_DIR,
    make_experiment_id,
    resolve_checkpoint_path,
    resolve_dataset_path,
    save_experiment_result,
)


_TRACE_CACHE_LOCK = threading.Lock()
_TRACE_CACHE: Dict[Tuple[str, int], List[VMTrace]] = {}


def load_traces_cached(dataset_id: str, max_vms: int) -> List[VMTrace]:
    """Loads Bitbrains traces deterministically with read-only in-memory caching."""
    dataset_path = resolve_dataset_path(dataset_id)
    cache_key = (str(dataset_path), int(max_vms))
    with _TRACE_CACHE_LOCK:
        cached = _TRACE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    loader = BitbrainsLoader()
    report = loader.load_with_report(
        directory_path=dataset_path,
        max_traces=max_vms,
        sort_files=True,
        recursive=True,
        load_disk=True,
    )
    with _TRACE_CACHE_LOCK:
        _TRACE_CACHE[cache_key] = report.valid_traces
    return report.valid_traces


def build_thermal_and_reward(req: SimulationRequest) -> Tuple[ThermalConfig, StateDiscretizerConfig, RewardConfig]:
    """Constructs engine configuration objects from validated request parameters."""
    thermal_cfg = ThermalConfig(
        ambient_temperature_c=req.ambient_temp,
        thermal_resistance_c_per_w=req.thermal_resistance,
        thermal_time_constant_tau=req.thermal_tau,
        recirculation_alpha=req.recirculation_alpha,
        slot_height_beta=req.slot_height_beta,
        hotspot_threshold_c=req.hotspot_threshold,
    )
    state_cfg = StateDiscretizerConfig(
        hotspot_threshold_c=req.hotspot_threshold,
        warm_threshold_c=req.warm_threshold,
    )
    rw = req.reward_weights
    reward_cfg = RewardConfig(
        w_success=rw.w_success,
        w_reject=rw.w_reject,
        w_util=rw.w_util,
        w_resource_balance=rw.w_resource_balance,
        w_overload=rw.w_overload,
        overload_threshold=rw.overload_threshold,
        w_energy=rw.w_energy,
        w_temp=rw.w_temp,
        w_temp_delta=rw.w_temp_delta,
        w_new_hotspot=rw.w_new_hotspot,
        w_hotspot_active=rw.w_hotspot_active,
        w_imbalance=rw.w_imbalance,
        ambient_temp_c=req.ambient_temp,
        hotspot_threshold_c=req.hotspot_threshold,
        w_disk_penalty=rw.w_disk_penalty,
        disk_saturation_threshold=rw.disk_saturation_threshold,
    )
    return thermal_cfg, state_cfg, reward_cfg


def build_datacenter(req: SimulationRequest) -> DataCenter:
    """Instantiates DataCenter with configured topology, capacities, and power curve."""
    return DataCenter.create_standard_datacenter(
        num_racks=req.racks,
        hosts_per_rack=req.hosts_per_rack,
        cpu_per_host=req.cpu_per_host,
        ram_per_host=req.ram_per_host,
        disk_io_per_host=req.disk_io_per_host,
        idle_power_w=req.idle_power_w,
        max_power_w=req.max_power_w,
        initial_temperature_c=req.ambient_temp,
        feature_set=req.feature_set,
    )


def _extract_result_payload(
    exp_id: str,
    req: SimulationRequest,
    dc: DataCenter,
    thermal_model: ThermalModel,
    metrics: MetricsCollector,
    execution_time_s: float,
    strategy: Any,
    checkpoint_ref: Optional[str] = None,
    training_history: Optional[List[Dict[str, Any]]] = None,
    phase_mode: str = "evaluation",
    source_type: str = "dashboard_run",
    rack_energy_kwh: Optional[Dict[int, float]] = None,
    host_energy_kwh: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Serializes DataCenter, ThermalModel, and MetricsCollector state to structured JSON."""
    summary = metrics.summary()
    df = metrics.to_dataframe()
    step_hours = float(req.step_interval_minutes) / 60.0

    # Cumulative energy calculation (kWh) derived directly from step-level IT power (W)
    cumulative_energy = 0.0
    timeseries: List[Dict[str, Any]] = []
    include_host_frames = (len(dc.hosts) * len(metrics.snapshots)) <= 25000

    for snap in metrics.snapshots:
        step_kwh = (snap.total_power_w / 1000.0) * step_hours
        cumulative_energy += step_kwh
        item: Dict[str, Any] = {
            "time_step": int(snap.time_step),
            "vms_arrived": int(snap.num_vms_arrived),
            "vms_placed": int(snap.num_vms_placed),
            "vms_rejected": int(snap.num_vms_rejected),
            "active_vms": int(snap.active_vm_count),
            "mean_cpu_util": round(float(snap.mean_cpu_utilization), 5),
            "mean_actual_cpu_util": round(float(snap.mean_actual_cpu_utilization), 5),
            "mean_ram_util": round(float(snap.mean_ram_utilization), 5),
            "mean_disk_io_util": round(float(snap.mean_disk_io_utilization), 5),
            "max_temp_c": round(float(snap.max_temperature_c), 3),
            "min_temp_c": round(float(snap.min_temperature_c), 3),
            "mean_temp_c": round(float(snap.mean_temperature_c), 3),
            "thermal_imbalance_std": round(float(snap.thermal_imbalance_std), 4),
            "hotspot_count": int(snap.hotspot_count),
            "total_power_w": round(float(snap.total_power_w), 2),
            "cumulative_energy_kwh": round(float(cumulative_energy), 5),
        }
        if include_host_frames:
            item["host_temperatures"] = {
                k: round(float(v), 2) for k, v in snap.host_temperatures.items()
            }
        timeseries.append(item)

    avg_temp_c = float(df["mean_temp_c"].mean()) if not df.empty else float(req.ambient_temp)
    min_temp_c = float(df["min_temp_c"].min()) if not df.empty else float(req.ambient_temp)
    peak_power_w = float(df["total_power_w"].max()) if not df.empty else 0.0

    acceptance_rate = float(summary.get("acceptance_rate", 1.0))
    summary["rejection_rate"] = 1.0 - acceptance_rate
    summary["average_temperature_c"] = avg_temp_c
    summary["min_temperature_c"] = min_temp_c
    summary["peak_total_power_w"] = peak_power_w
    summary["total_energy_kwh"] = cumulative_energy
    summary["step_interval_minutes"] = req.step_interval_minutes
    summary["execution_time_s"] = round(execution_time_s, 4)
    summary["pue_supported"] = False
    summary["pue_note"] = (
        "Facility-level PUE is not computed because ThermoPlace models server IT power "
        "(idle_power_w to max_power_w) without facility cooling/chiller power."
    )

    if isinstance(strategy, QLearningSimulatorStrategy):
        summary["cumulative_reward"] = float(strategy.last_episode_reward)
        summary["q_table_entries"] = int(strategy.q_table_size)
        summary["total_q_updates"] = int(strategy.stats.total_q_updates)
        summary["epsilon"] = float(strategy.agent.epsilon)
    else:
        summary["cumulative_reward"] = None
        summary["q_table_entries"] = None
        summary["total_q_updates"] = 0
        summary["epsilon"] = None

    # Build rack & host states from the actual DataCenter and ThermalModel
    rack_map: Dict[int, Any] = {r.rack_id: r for r in dc.racks}
    hosts_payload: List[Dict[str, Any]] = []
    racks_payload: List[Dict[str, Any]] = []

    for rack in dc.racks:
        r_hosts = rack.hosts
        r_power = sum(thermal_model.estimate_host_power_w(h) for h in r_hosts)
        r_temps = [h.simulated_temperature_c for h in r_hosts]
        r_cpu = [h.cpu_utilization for h in r_hosts]
        r_ram = [h.ram_utilization for h in r_hosts]
        r_disk = [h.disk_io_utilization for h in r_hosts]
        r_vms = sum(len(h.allocated_vms) for h in r_hosts)

        racks_payload.append({
            "rack_id": rack.rack_id,
            "label": f"R{rack.rack_id}",
            "host_count": len(r_hosts),
            "active_vm_count": r_vms,
            "total_power_w": round(float(r_power), 2),
            "total_energy_kwh": round(float((rack_energy_kwh or {}).get(rack.rack_id, 0.0)), 5),
            "mean_temperature_c": round(float(np.mean(r_temps)) if r_temps else req.ambient_temp, 2),
            "max_temperature_c": round(float(np.max(r_temps)) if r_temps else req.ambient_temp, 2),
            "cpu_utilization": round(float(np.mean(r_cpu)) if r_cpu else 0.0, 4),
            "ram_utilization": round(float(np.mean(r_ram)) if r_ram else 0.0, 4),
            "disk_io_utilization": round(float(np.mean(r_disk)) if r_disk else 0.0, 4),
        })

        for host in r_hosts:
            est_power = thermal_model.estimate_host_power_w(host)
            inlet_temp = thermal_model.estimate_inlet_temperature_c(host, rack)
            vm_summaries = [
                {
                    "vm_id": str(v.vm_id),
                    "cpu_demand": int(v.cpu_demand),
                    "ram_demand": int(v.ram_demand),
                    "disk_io_demand": round(float(getattr(v, "disk_io_demand", 0.0)), 2),
                    "current_cpu_pct": round(float(v.current_cpu_utilization or 0.0), 2),
                    "remaining_duration": int(v.remaining_duration),
                }
                for v in list(host.allocated_vms.values())[:25]
            ]
            hosts_payload.append({
                "host_id": host.host_id,
                "rack_id": host.rack_id,
                "rack_slot": host.rack_slot,
                "total_cpu": host.total_cpu,
                "used_cpu": host.used_cpu,
                "available_cpu": host.available_cpu,
                "cpu_utilization": round(float(host.cpu_utilization), 4),
                "actual_cpu_utilization": round(float(host.actual_cpu_utilization), 4),
                "total_ram": host.total_ram,
                "used_ram": host.used_ram,
                "available_ram": host.available_ram,
                "ram_utilization": round(float(host.ram_utilization), 4),
                "total_disk_io": round(float(host.total_disk_io), 2),
                "used_disk_io": round(float(host.used_disk_io), 2),
                "used_disk_read": round(float(host.used_disk_read), 2),
                "used_disk_write": round(float(host.used_disk_write), 2),
                "available_disk_io": round(float(host.available_disk_io), 2),
                "disk_io_utilization": round(float(host.disk_io_utilization), 4),
                "actual_disk_io_utilization": round(float(host.actual_disk_io_utilization), 4),
                "simulated_temperature_c": round(float(host.simulated_temperature_c), 2),
                "inlet_temperature_c": round(float(inlet_temp), 2),
                "is_hotspot": bool(thermal_model.is_hotspot(host)),
                "estimated_power_w": round(float(est_power), 2),
                "energy_kwh": round(float((host_energy_kwh or {}).get(host.host_id, 0.0)), 5),
                "idle_power_w": float(host.idle_power_w),
                "max_power_w": float(host.max_power_w),
                "active_vm_count": len(host.allocated_vms),
                "active_vms": vm_summaries,
            })

    return {
        "exp_id": exp_id,
        "name": req.name or f"{req.algorithm} · {req.feature_set} · {req.max_vms} VMs",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "completed",
        "source_type": source_type,
        "phase_mode": phase_mode,
        "checkpoint_ref": checkpoint_ref,
        "execution_time_s": round(execution_time_s, 4),
        "config": req.model_dump(),
        "summary": summary,
        "racks": racks_payload,
        "hosts": hosts_payload,
        "timeseries": timeseries,
        "training_history": training_history or [],
    }


def execute_simulation_sync(
    req: SimulationRequest,
    exp_id: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Any] = None,
    persist: bool = True,
    source_type: str = "dashboard_run",
) -> Dict[str, Any]:
    """Executes one complete ThermoPlace simulation (and optional Q-learning training)."""
    exp_id = exp_id or make_experiment_id("sim")
    traces = load_traces_cached(req.dataset_id, req.max_vms)
    thermal_cfg, state_cfg, reward_cfg = build_thermal_and_reward(req)
    step_hours = float(req.step_interval_minutes) / 60.0

    # Schedule workload
    gen = TraceWorkloadGenerator(
        traces=traces,
        arrival_rate_lambda=req.arrival_rate,
        max_arrival_time=req.steps,
        seed=req.seed,
    )

    training_history_dicts: List[Dict[str, Any]] = []
    checkpoint_ref: Optional[str] = None
    trained_agent: Optional[QLearningPlacementAgent] = None

    t0 = time.perf_counter()

    # Optional multi-episode training prior to clean greedy evaluation
    if req.algorithm == "q_learning" and req.q_learning_mode == "train":
        train_cfg = TrainingConfig(
            episodes=req.episodes,
            learning_rate=req.learning_rate,
            discount_factor=req.discount_factor,
            initial_epsilon=req.initial_epsilon,
            min_epsilon=req.min_epsilon,
            epsilon_decay=req.epsilon_decay,
            seed=req.seed,
            max_vms=req.max_vms,
            steps=req.steps,
            racks=req.racks,
            hosts_per_rack=req.hosts_per_rack,
            cpu_per_host=req.cpu_per_host,
            ram_per_host=req.ram_per_host,
            arrival_rate=req.arrival_rate,
            ambient_temp=req.ambient_temp,
            hotspot_threshold=req.hotspot_threshold,
            features=req.feature_set,
            disk_io_per_host=req.disk_io_per_host,
            save_plots=False,
            save_model=False,
        )
        base_agent = None
        if req.checkpoint_id:
            ckpt_path = resolve_checkpoint_path(req.checkpoint_id)
            base_agent = QLearningPlacementAgent.load_from_file(
                ckpt_path,
                validate_config=True,
                feature_set=req.feature_set,
            )
            base_agent.learning_rate = req.learning_rate
            base_agent.discount_factor = req.discount_factor
            base_agent.epsilon = req.initial_epsilon
            base_agent.min_epsilon = req.min_epsilon
            base_agent.epsilon_decay = req.epsilon_decay
        else:
            base_agent = QLearningPlacementAgent(
                learning_rate=req.learning_rate,
                discount_factor=req.discount_factor,
                epsilon=req.initial_epsilon,
                min_epsilon=req.min_epsilon,
                epsilon_decay=req.epsilon_decay,
                seed=req.seed,
                state_config=state_cfg,
                feature_set=req.feature_set,
            )

        trainer = QLearningTrainer(
            config=train_cfg,
            agent=base_agent,
            reward_config=reward_cfg,
            workload_generator=gen,
        )
        # Apply custom thermal and host power curves to trainer components
        trainer.thermal_model = ThermalModel(config=thermal_cfg)
        trainer.datacenter = build_datacenter(req)
        trainer.simulator = Simulator(datacenter=trainer.datacenter, thermal_model=trainer.thermal_model)

        for ep in range(1, req.episodes + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Simulation job cancelled during Q-Learning training.")
            rec = trainer.run_episode(ep)
            training_history_dicts.append(rec.to_dict(include_disk=(req.feature_set != "cpu_ram")))
            if progress_cb is not None:
                progress_cb(
                    phase="training",
                    progress=0.8 * (ep / max(1, req.episodes)),
                    message=f"Training episode {ep}/{req.episodes} (eps={rec.epsilon:.3f}, placed={rec.successful_placements})",
                )

        trained_agent = trainer.agent
        # Save trained checkpoint into isolated experiment folder (never overwrite existing checkpoints)
        if persist:
            exp_ckpt_path = WEB_EXPERIMENTS_DIR / exp_id / "q_table.json"
            trained_agent.save(
                exp_ckpt_path,
                metadata={
                    "exp_id": exp_id,
                    "source": "dashboard_training",
                    "episodes": req.episodes,
                    "seed": req.seed,
                },
                backup_existing=False,
            )
            checkpoint_ref = f"results/web/experiments/{exp_id}/q_table.json"

    # Build clean evaluation run (for all algorithms, including newly trained Q-Learning in greedy mode)
    dc = build_datacenter(req)
    thermal_model = ThermalModel(config=thermal_cfg)
    sim = Simulator(datacenter=dc, thermal_model=thermal_model)
    schedule = gen.generate_schedule_by_step(total_time_steps=req.steps)

    if req.algorithm == "first_fit":
        strategy = FirstFitPlacement(feature_set=req.feature_set)
    elif req.algorithm == "random_feasible":
        strategy = RandomFeasiblePlacement(seed=req.seed, feature_set=req.feature_set)
    else:
        if trained_agent is not None:
            eval_agent = trained_agent
        elif req.checkpoint_id:
            ckpt_path = resolve_checkpoint_path(req.checkpoint_id)
            eval_agent = QLearningPlacementAgent.load_from_file(
                ckpt_path,
                validate_config=True,
                feature_set=req.feature_set,
            )
            try:
                checkpoint_ref = f"models/qlearning/{ckpt_path.relative_to(MODELS_ROOT).as_posix()}"
            except ValueError:
                checkpoint_ref = str(req.checkpoint_id)
        else:
            eval_agent = QLearningPlacementAgent(
                learning_rate=req.learning_rate,
                discount_factor=req.discount_factor,
                epsilon=0.0,
                min_epsilon=req.min_epsilon,
                epsilon_decay=req.epsilon_decay,
                seed=req.seed,
                state_config=state_cfg,
                feature_set=req.feature_set,
            )

        eval_agent.epsilon = 0.0
        strategy = QLearningSimulatorStrategy(
            agent=eval_agent,
            reward_config=reward_cfg,
            training=False,
        )

    metrics = MetricsCollector(algorithm_name=strategy.name, thermal_model=thermal_model)
    rack_energy_kwh: Dict[int, float] = {r.rack_id: 0.0 for r in dc.racks}
    host_energy_kwh: Dict[str, float] = {h.host_id: 0.0 for h in dc.hosts}

    base_prog = 0.8 if (req.algorithm == "q_learning" and req.q_learning_mode == "train") else 0.0
    span_prog = 1.0 - base_prog

    for t in range(req.steps):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Simulation job cancelled.")
        arriving = schedule.get(t, [])
        sim.step(time_step=t, arriving_vms=arriving, strategy=strategy, metrics=metrics)

        # Track per-rack and per-host cumulative IT energy from post-step host power
        for rack in dc.racks:
            r_pwr = 0.0
            for host in rack.hosts:
                h_pwr = thermal_model.estimate_host_power_w(host)
                host_energy_kwh[host.host_id] += (h_pwr / 1000.0) * step_hours
                r_pwr += h_pwr
            rack_energy_kwh[rack.rack_id] += (r_pwr / 1000.0) * step_hours

        if progress_cb is not None and (t % max(1, req.steps // 20) == 0 or t == req.steps - 1):
            progress_cb(
                phase="evaluating",
                progress=base_prog + span_prog * ((t + 1) / req.steps),
                message=f"Step {t + 1}/{req.steps} · Placed {metrics.total_placed_vms} / {metrics.total_arrived_vms} VMs",
                current_step=t + 1,
                total_steps=req.steps,
            )

    strategy.on_simulation_end(datacenter=dc)
    elapsed = time.perf_counter() - t0

    result = _extract_result_payload(
        exp_id=exp_id,
        req=req,
        dc=dc,
        thermal_model=thermal_model,
        metrics=metrics,
        execution_time_s=elapsed,
        strategy=strategy,
        checkpoint_ref=checkpoint_ref,
        training_history=training_history_dicts,
        phase_mode="train_then_eval" if (req.algorithm == "q_learning" and req.q_learning_mode == "train") else "evaluation",
        source_type=source_type,
        rack_energy_kwh=rack_energy_kwh,
        host_energy_kwh=host_energy_kwh,
    )

    if persist:
        save_experiment_result(exp_id, result)

    return result


class SimulationJobManager:
    """Thread-pool asynchronous manager for simulator jobs with cancellation."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="thermo-sim")
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._cancel_flags: Dict[str, threading.Event] = {}

    def submit_simulation(self, req: SimulationRequest) -> Dict[str, Any]:
        job_id = make_experiment_id("sim")
        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_flags[job_id] = cancel_ev
            self._jobs[job_id] = {
                "job_id": job_id,
                "kind": "simulation",
                "status": "queued",
                "phase": "queued",
                "progress": 0.0,
                "current_step": 0,
                "total_steps": req.steps,
                "message": "Queued for execution",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "error": None,
                "result": None,
            }

        def _worker() -> None:
            with self._lock:
                self._jobs[job_id]["status"] = "running"
                self._jobs[job_id]["phase"] = "initializing"
                self._jobs[job_id]["message"] = "Loading Bitbrains workload traces..."

            def _on_progress(**kwargs: Any) -> None:
                with self._lock:
                    for k, v in kwargs.items():
                        self._jobs[job_id][k] = v

            try:
                result = execute_simulation_sync(
                    req=req,
                    exp_id=job_id,
                    cancel_event=cancel_ev,
                    progress_cb=_on_progress,
                    persist=True,
                )
                with self._lock:
                    self._jobs[job_id]["status"] = "completed"
                    self._jobs[job_id]["phase"] = "completed"
                    self._jobs[job_id]["progress"] = 1.0
                    self._jobs[job_id]["current_step"] = req.steps
                    self._jobs[job_id]["message"] = "Simulation completed"
                    self._jobs[job_id]["result"] = result
            except InterruptedError as exc:
                with self._lock:
                    self._jobs[job_id]["status"] = "cancelled"
                    self._jobs[job_id]["phase"] = "cancelled"
                    self._jobs[job_id]["message"] = str(exc)
            except Exception as exc:
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["phase"] = "failed"
                    self._jobs[job_id]["error"] = str(exc)
                    self._jobs[job_id]["message"] = f"Failed: {exc}"

        self._executor.submit(_worker)
        return self.get_job(job_id)

    def submit_comparison(self, req: ComparisonRequest) -> Dict[str, Any]:
        """Runs First Fit, Random Feasible, and Q-Learning synchronously inside one async job."""
        job_id = make_experiment_id("cmp")
        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_flags[job_id] = cancel_ev
            self._jobs[job_id] = {
                "job_id": job_id,
                "kind": "comparison",
                "status": "queued",
                "phase": "queued",
                "progress": 0.0,
                "message": "Queued 3-way algorithm comparison",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "error": None,
                "result": None,
            }

        def _worker() -> None:
            try:
                with self._lock:
                    self._jobs[job_id]["status"] = "running"
                    self._jobs[job_id]["phase"] = "first_fit"
                    self._jobs[job_id]["message"] = "Running First-Fit baseline..."

                runs: List[Dict[str, Any]] = []
                # 1. First Fit
                ff_req = req.base_config.model_copy(update={
                    "algorithm": "first_fit",
                    "q_learning_mode": "eval",
                    "name": f"First-Fit ({req.base_config.feature_set})",
                })
                runs.append(
                    execute_simulation_sync(
                        ff_req,
                        exp_id=f"{job_id}_ff",
                        cancel_event=cancel_ev,
                        persist=True,
                        source_type="comparison_run",
                    )
                )
                with self._lock:
                    self._jobs[job_id]["progress"] = 0.33
                    self._jobs[job_id]["phase"] = "random_feasible"
                    self._jobs[job_id]["message"] = "Running Random Feasible Placement..."

                # 2. Random Feasible
                rf_req = req.base_config.model_copy(update={
                    "algorithm": "random_feasible",
                    "q_learning_mode": "eval",
                    "name": f"Random-Feasible ({req.base_config.feature_set})",
                })
                runs.append(
                    execute_simulation_sync(
                        rf_req,
                        exp_id=f"{job_id}_rf",
                        cancel_event=cancel_ev,
                        persist=True,
                        source_type="comparison_run",
                    )
                )
                with self._lock:
                    self._jobs[job_id]["progress"] = 0.66
                    self._jobs[job_id]["phase"] = "q_learning"
                    self._jobs[job_id]["message"] = "Running Q-Learning evaluation..."

                # 3. Q-Learning (checkpoint eval or quick train+eval)
                ql_mode = "eval" if req.checkpoint_id else "train"
                ql_req = req.base_config.model_copy(update={
                    "algorithm": "q_learning",
                    "q_learning_mode": ql_mode,
                    "checkpoint_id": req.checkpoint_id,
                    "episodes": req.q_train_episodes,
                    "name": f"Q-Learning ({req.base_config.feature_set})",
                })
                runs.append(
                    execute_simulation_sync(
                        ql_req,
                        exp_id=f"{job_id}_ql",
                        cancel_event=cancel_ev,
                        persist=True,
                        source_type="comparison_run",
                    )
                )

                with self._lock:
                    self._jobs[job_id]["status"] = "completed"
                    self._jobs[job_id]["phase"] = "completed"
                    self._jobs[job_id]["progress"] = 1.0
                    self._jobs[job_id]["message"] = "3-way comparison completed"
                    self._jobs[job_id]["result"] = {"comparison_id": job_id, "runs": runs}
            except InterruptedError as exc:
                with self._lock:
                    self._jobs[job_id]["status"] = "cancelled"
                    self._jobs[job_id]["phase"] = "cancelled"
                    self._jobs[job_id]["message"] = str(exc)
            except Exception as exc:
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["phase"] = "failed"
                    self._jobs[job_id]["error"] = str(exc)
                    self._jobs[job_id]["message"] = f"Failed: {exc}"

        self._executor.submit(_worker)
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def cancel_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            ev = self._cancel_flags.get(job_id)
            job = self._jobs.get(job_id)
            if ev is None or job is None:
                return None
            ev.set()
            if job["status"] == "queued":
                job["status"] = "cancelled"
                job["message"] = "Cancelled while queued"
            return dict(job)
