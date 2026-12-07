"""Optimization Lab parameter search engine for ThermoPlace.

Executes bounded grid search or random search over Q-Learning hyperparameters,
reward weights, and feature/algorithm configurations, keeping training and
evaluation workloads strictly separated, and computes Pareto-optimal trade-offs.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import itertools
import random
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from src.placement.first_fit import FirstFitPlacement
from src.placement.random_feasible import RandomFeasiblePlacement
from src.qlearning.agent import QLearningPlacementAgent
from src.qlearning.strategy import QLearningSimulatorStrategy
from src.qlearning.trainer import QLearningTrainer, TrainingConfig
from src.simulator import Simulator
from src.thermal import ThermalModel
from src.workload import TraceWorkloadGenerator

from backend.runner import build_datacenter, build_thermal_and_reward, load_traces_cached
from backend.schemas import OptimizationObjectiveType, OptimizationSearchRequest
from backend.storage import (
    WEB_OPTIMIZATIONS_DIR,
    make_experiment_id,
    save_optimization_result,
)


def _generate_candidate_configs(req: OptimizationSearchRequest) -> List[Dict[str, Any]]:
    """Builds candidate hyperparameter/reward tuples capped safely at max_configurations."""
    if req.algorithm != "q_learning":
        return [{
            "alpha": req.base_config.learning_rate,
            "gamma": req.base_config.discount_factor,
            "initial_epsilon": req.base_config.initial_epsilon,
            "epsilon_decay": req.base_config.epsilon_decay,
            "w_temp": req.base_config.reward_weights.w_temp,
            "w_imbalance": req.base_config.reward_weights.w_imbalance,
            "w_new_hotspot": req.base_config.reward_weights.w_new_hotspot,
            "w_energy": req.base_config.reward_weights.w_energy,
            "w_resource_balance": req.base_config.reward_weights.w_resource_balance,
            "w_disk_penalty": req.base_config.reward_weights.w_disk_penalty,
        }]

    all_combos = list(itertools.product(
        req.learning_rates,
        req.discount_factors,
        req.initial_epsilons,
        req.epsilon_decays,
        req.w_temp_values,
        req.w_imbalance_values,
        req.w_new_hotspot_values,
        req.w_energy_values,
        req.w_resource_balance_values,
        req.w_disk_penalty_values,
    ))

    if req.search_strategy == "random" and len(all_combos) > req.max_configurations:
        rng = random.Random(req.train_seed)
        selected = rng.sample(all_combos, req.max_configurations)
    else:
        selected = all_combos[: req.max_configurations]

    candidates = []
    for c in selected:
        candidates.append({
            "alpha": float(c[0]),
            "gamma": float(c[1]),
            "initial_epsilon": float(c[2]),
            "epsilon_decay": float(c[3]),
            "w_temp": float(c[4]),
            "w_imbalance": float(c[5]),
            "w_new_hotspot": float(c[6]),
            "w_energy": float(c[7]),
            "w_resource_balance": float(c[8]),
            "w_disk_penalty": float(c[9]),
        })
    return candidates


def _objective_value(trial: Dict[str, Any], obj: OptimizationObjectiveType) -> float:
    """Extracts the minimization objective scalar for a completed trial."""
    m = trial["metrics"]
    if obj == "energy_kwh":
        return float(m["energy_kwh"])
    if obj == "thermal_imbalance":
        return float(m["average_thermal_imbalance_std"])
    if obj == "hotspot_events":
        return float(m["cumulative_hotspot_events"])
    if obj == "rejection_rate":
        return float(m["rejection_rate"])
    if obj == "resource_balance":
        return float(m["resource_imbalance_score"])
    return 0.0


def compute_pareto_and_rankings(
    trials: List[Dict[str, Any]],
    objectives: List[OptimizationObjectiveType],
) -> Dict[str, Any]:
    """Marks Pareto-optimal trials (minimization) and ranks configurations per objective."""
    if not trials:
        return {"pareto_ids": [], "best_per_objective": {}}

    # Compute Pareto dominance: A dominates B if A <= B on all objectives and < on at least one
    pareto_ids: List[str] = []
    for i, t_i in enumerate(trials):
        dominated = False
        vals_i = [_objective_value(t_i, obj) for obj in objectives]
        for j, t_j in enumerate(trials):
            if i == j:
                continue
            vals_j = [_objective_value(t_j, obj) for obj in objectives]
            if all(vj <= vi + 1e-12 for vj, vi in zip(vals_j, vals_i)) and any(
                vj < vi - 1e-12 for vj, vi in zip(vals_j, vals_i)
            ):
                dominated = True
                break
        t_i["pareto_optimal"] = not dominated
        if not dominated:
            pareto_ids.append(t_i["trial_id"])

    # Min-max normalize each objective across trials to compute an equal-weight trade-off score
    norms: Dict[str, Dict[str, float]] = {t["trial_id"]: {} for t in trials}
    best_per_objective: Dict[str, Dict[str, Any]] = {}
    for obj in objectives:
        raw_vals = [_objective_value(t, obj) for t in trials]
        lo, hi = min(raw_vals), max(raw_vals)
        span = max(1e-12, hi - lo)
        best_idx = int(np.argmin(raw_vals))
        best_per_objective[obj] = {
            "trial_id": trials[best_idx]["trial_id"],
            "value": raw_vals[best_idx],
            "params": trials[best_idx]["params"],
        }
        for t, v in zip(trials, raw_vals):
            norms[t["trial_id"]][obj] = (v - lo) / span if hi > lo else 0.0

    for t in trials:
        scores = list(norms[t["trial_id"]].values())
        t["composite_score"] = round(float(np.mean(scores)) if scores else 0.0, 4)

    ranked = sorted(trials, key=lambda x: (x["composite_score"], -x["metrics"]["acceptance_rate"]))
    for idx, t in enumerate(ranked, start=1):
        t["rank"] = idx

    return {
        "pareto_ids": pareto_ids,
        "best_per_objective": best_per_objective,
    }


class OptimizationJobManager:
    """Asynchronous manager for Optimization Lab parameter-search experiments."""

    def __init__(self, max_workers: int = 1) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="thermo-opt")
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._cancel_flags: Dict[str, threading.Event] = {}

    def submit_optimization(self, req: OptimizationSearchRequest) -> Dict[str, Any]:
        opt_id = make_experiment_id("opt")
        cancel_ev = threading.Event()
        candidates = _generate_candidate_configs(req)
        total_trials = len(candidates)

        job_state: Dict[str, Any] = {
            "opt_id": opt_id,
            "name": req.name or f"Optimization ({req.algorithm} · {req.search_strategy} · {total_trials} configs)",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "status": "queued",
            "progress": 0.0,
            "completed_trials": 0,
            "total_trials": total_trials,
            "message": f"Queued {total_trials} configurations across {len(req.eval_seeds)} evaluation seeds",
            "error": None,
            "request": req.model_dump(),
            "trials": [],
            "pareto_ids": [],
            "best_per_objective": {},
            "tradeoff_disclaimer": (
                "No single configuration is universally optimal across conflicting objectives. "
                "Pareto-optimal trials represent non-dominated trade-offs across your selected goals."
            ),
        }

        with self._lock:
            self._cancel_flags[opt_id] = cancel_ev
            self._jobs[opt_id] = job_state

        def _worker() -> None:
            try:
                with self._lock:
                    self._jobs[opt_id]["status"] = "running"
                    self._jobs[opt_id]["message"] = "Loading Bitbrains dataset traces..."

                base = req.base_config
                traces = load_traces_cached(base.dataset_id, base.max_vms)
                opt_dir = WEB_OPTIMIZATIONS_DIR / opt_id
                opt_dir.mkdir(parents=True, exist_ok=True)
                step_hours = float(base.step_interval_minutes) / 60.0

                # Build shared deterministic evaluation schedules (strictly separate from train_seed)
                eval_schedules: Dict[int, Any] = {}
                for eseed in req.eval_seeds:
                    egen = TraceWorkloadGenerator(
                        traces=traces,
                        arrival_rate_lambda=base.arrival_rate,
                        max_arrival_time=base.steps,
                        seed=eseed,
                    )
                    eval_schedules[eseed] = egen.generate_schedule_by_step(total_time_steps=base.steps)

                trials_out: List[Dict[str, Any]] = []

                for idx, params in enumerate(candidates, start=1):
                    if cancel_ev.is_set():
                        raise InterruptedError("Optimization job cancelled by user.")

                    trial_id = f"trial_{idx:02d}"
                    trial_dir = opt_dir / trial_id
                    trial_dir.mkdir(parents=True, exist_ok=True)

                    with self._lock:
                        self._jobs[opt_id]["message"] = (
                            f"Evaluating config {idx}/{total_trials} "
                            f"(alpha={params['alpha']}, gamma={params['gamma']})"
                        )

                    # Build trial SimulationRequest copy with candidate params & reward weights
                    trial_rw = base.reward_weights.model_copy(update={
                        "w_temp": params["w_temp"],
                        "w_imbalance": params["w_imbalance"],
                        "w_new_hotspot": params["w_new_hotspot"],
                        "w_energy": params["w_energy"],
                        "w_resource_balance": params["w_resource_balance"],
                        "w_disk_penalty": params["w_disk_penalty"],
                    })
                    trial_cfg = base.model_copy(update={
                        "learning_rate": params["alpha"],
                        "discount_factor": params["gamma"],
                        "initial_epsilon": params["initial_epsilon"],
                        "epsilon_decay": params["epsilon_decay"],
                        "reward_weights": trial_rw,
                    })

                    thermal_cfg, state_cfg, reward_cfg = build_thermal_and_reward(trial_cfg)
                    t_start = time.perf_counter()
                    trained_agent: Optional[QLearningPlacementAgent] = None
                    training_summary: Optional[Dict[str, Any]] = None
                    ckpt_rel: Optional[str] = None

                    # 1. Train fresh Q-Learning agent on train_seed (only if algorithm == q_learning)
                    if req.algorithm == "q_learning":
                        train_gen = TraceWorkloadGenerator(
                            traces=traces,
                            arrival_rate_lambda=trial_cfg.arrival_rate,
                            max_arrival_time=trial_cfg.steps,
                            seed=req.train_seed,
                        )
                        t_cfg = TrainingConfig(
                            episodes=req.train_episodes,
                            learning_rate=params["alpha"],
                            discount_factor=params["gamma"],
                            initial_epsilon=params["initial_epsilon"],
                            min_epsilon=trial_cfg.min_epsilon,
                            epsilon_decay=params["epsilon_decay"],
                            seed=req.train_seed,
                            max_vms=trial_cfg.max_vms,
                            steps=trial_cfg.steps,
                            racks=trial_cfg.racks,
                            hosts_per_rack=trial_cfg.hosts_per_rack,
                            cpu_per_host=trial_cfg.cpu_per_host,
                            ram_per_host=trial_cfg.ram_per_host,
                            arrival_rate=trial_cfg.arrival_rate,
                            ambient_temp=trial_cfg.ambient_temp,
                            hotspot_threshold=trial_cfg.hotspot_threshold,
                            features=trial_cfg.feature_set,
                            disk_io_per_host=trial_cfg.disk_io_per_host,
                            save_plots=False,
                            save_model=False,
                        )
                        fresh_agent = QLearningPlacementAgent(
                            learning_rate=params["alpha"],
                            discount_factor=params["gamma"],
                            epsilon=params["initial_epsilon"],
                            min_epsilon=trial_cfg.min_epsilon,
                            epsilon_decay=params["epsilon_decay"],
                            seed=req.train_seed,
                            state_config=state_cfg,
                            feature_set=trial_cfg.feature_set,
                        )
                        trainer = QLearningTrainer(
                            config=t_cfg,
                            agent=fresh_agent,
                            reward_config=reward_cfg,
                            workload_generator=train_gen,
                        )
                        trainer.thermal_model = ThermalModel(config=thermal_cfg)
                        trainer.datacenter = build_datacenter(trial_cfg)
                        trainer.simulator = Simulator(
                            datacenter=trainer.datacenter,
                            thermal_model=trainer.thermal_model,
                        )
                        ep_records = []
                        for ep in range(1, req.train_episodes + 1):
                            if cancel_ev.is_set():
                                raise InterruptedError("Optimization job cancelled during training.")
                            rec = trainer.run_episode(ep)
                            ep_records.append(rec.to_dict(include_disk=(trial_cfg.feature_set != "cpu_ram")))

                        trained_agent = trainer.agent
                        ckpt_file = trial_dir / "q_table.json"
                        trained_agent.save(
                            ckpt_file,
                            metadata={"opt_id": opt_id, "trial_id": trial_id, "train_seed": req.train_seed},
                            backup_existing=False,
                        )
                        ckpt_rel = f"results/web/optimizations/{opt_id}/{trial_id}/q_table.json"
                        training_summary = {
                            "episodes": req.train_episodes,
                            "final_training_reward": ep_records[-1]["cumulative_reward"] if ep_records else 0.0,
                            "q_table_entries": len(trained_agent.q_table),
                            "history": ep_records,
                        }

                    # 2. Evaluate strictly in greedy mode across eval_seeds
                    seed_metrics: List[Dict[str, Any]] = []
                    for eseed in req.eval_seeds:
                        if cancel_ev.is_set():
                            raise InterruptedError("Optimization job cancelled during evaluation.")

                        dc_eval = build_datacenter(trial_cfg)
                        tm_eval = ThermalModel(config=thermal_cfg)
                        sim_eval = Simulator(datacenter=dc_eval, thermal_model=tm_eval)
                        sched = eval_schedules[eseed]
                        Simulator.reset_workload(sched)

                        if req.algorithm == "first_fit":
                            strat = FirstFitPlacement(feature_set=trial_cfg.feature_set)
                        elif req.algorithm == "random_feasible":
                            strat = RandomFeasiblePlacement(seed=eseed, feature_set=trial_cfg.feature_set)
                        else:
                            eval_agent = QLearningPlacementAgent.load_from_file(
                                trial_dir / "q_table.json",
                                validate_config=True,
                                feature_set=trial_cfg.feature_set,
                            )
                            eval_agent.epsilon = 0.0
                            strat = QLearningSimulatorStrategy(
                                agent=eval_agent,
                                reward_config=reward_cfg,
                                training=False,
                            )

                        metrics_col = sim_eval.run(
                            workload_schedule=sched,
                            strategy=strat,
                            total_steps=trial_cfg.steps,
                        )
                        summ = metrics_col.summary()
                        df = metrics_col.to_dataframe()
                        energy_kwh = float(df["total_power_w"].sum() / 1000.0 * step_hours) if not df.empty else 0.0
                        cpu_u = float(summ.get("average_cpu_utilization", 0.0))
                        ram_u = float(summ.get("average_ram_utilization", 0.0))
                        disk_u = float(summ.get("average_disk_io_utilization", 0.0))
                        dims = [cpu_u, ram_u] + ([disk_u] if trial_cfg.feature_set != "cpu_ram" else [])
                        res_imbal = float(np.std(dims))

                        seed_metrics.append({
                            "eval_seed": eseed,
                            "acceptance_rate": float(summ.get("acceptance_rate", 0.0)),
                            "rejection_rate": 1.0 - float(summ.get("acceptance_rate", 0.0)),
                            "total_placed_vms": int(summ.get("total_placed_vms", 0)),
                            "total_rejected_vms": int(summ.get("total_rejected_vms", 0)),
                            "average_cpu_utilization": cpu_u,
                            "average_ram_utilization": ram_u,
                            "average_disk_io_utilization": disk_u,
                            "resource_imbalance_score": res_imbal,
                            "peak_temperature_c": float(summ.get("peak_temperature_c", trial_cfg.ambient_temp)),
                            "average_thermal_imbalance_std": float(summ.get("average_thermal_imbalance_std", 0.0)),
                            "cumulative_hotspot_events": int(summ.get("cumulative_hotspot_events", 0)),
                            "average_total_power_w": float(summ.get("average_total_power_w", 0.0)),
                            "energy_kwh": energy_kwh,
                            "cumulative_reward": float(strat.last_episode_reward) if isinstance(strat, QLearningSimulatorStrategy) else 0.0,
                        })

                    elapsed = round(time.perf_counter() - t_start, 3)

                    def _mean(key: str) -> float:
                        return float(np.mean([sm[key] for sm in seed_metrics]))

                    agg = {
                        "acceptance_rate": round(_mean("acceptance_rate"), 4),
                        "rejection_rate": round(_mean("rejection_rate"), 4),
                        "total_placed_vms": round(_mean("total_placed_vms"), 2),
                        "total_rejected_vms": round(_mean("total_rejected_vms"), 2),
                        "average_cpu_utilization": round(_mean("average_cpu_utilization"), 4),
                        "average_ram_utilization": round(_mean("average_ram_utilization"), 4),
                        "average_disk_io_utilization": round(_mean("average_disk_io_utilization"), 4),
                        "resource_imbalance_score": round(_mean("resource_imbalance_score"), 4),
                        "peak_temperature_c": round(_mean("peak_temperature_c"), 2),
                        "average_thermal_imbalance_std": round(_mean("average_thermal_imbalance_std"), 4),
                        "cumulative_hotspot_events": round(_mean("cumulative_hotspot_events"), 2),
                        "average_total_power_w": round(_mean("average_total_power_w"), 2),
                        "energy_kwh": round(_mean("energy_kwh"), 5),
                        "cumulative_reward": round(_mean("cumulative_reward"), 3),
                    }

                    trials_out.append({
                        "trial_id": trial_id,
                        "params": params,
                        "checkpoint_ref": ckpt_rel,
                        "training_summary": training_summary,
                        "seed_results": seed_metrics,
                        "metrics": agg,
                        "execution_time_s": elapsed,
                        "pareto_optimal": False,
                        "composite_score": 0.0,
                        "rank": idx,
                    })

                    analysis = compute_pareto_and_rankings(trials_out, req.objectives)
                    with self._lock:
                        self._jobs[opt_id]["completed_trials"] = idx
                        self._jobs[opt_id]["progress"] = idx / total_trials
                        self._jobs[opt_id]["trials"] = list(trials_out)
                        self._jobs[opt_id]["pareto_ids"] = analysis["pareto_ids"]
                        self._jobs[opt_id]["best_per_objective"] = analysis["best_per_objective"]

                with self._lock:
                    self._jobs[opt_id]["status"] = "completed"
                    self._jobs[opt_id]["progress"] = 1.0
                    self._jobs[opt_id]["message"] = f"Optimization complete ({total_trials} configurations evaluated)"
                    snapshot = dict(self._jobs[opt_id])

                save_optimization_result(opt_id, snapshot)

            except InterruptedError as exc:
                with self._lock:
                    self._jobs[opt_id]["status"] = "cancelled"
                    self._jobs[opt_id]["message"] = str(exc)
            except Exception as exc:
                with self._lock:
                    self._jobs[opt_id]["status"] = "failed"
                    self._jobs[opt_id]["error"] = str(exc)
                    self._jobs[opt_id]["message"] = f"Optimization failed: {exc}"

        self._executor.submit(_worker)
        return self.get_job(opt_id)

    def get_job(self, opt_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(opt_id)
            return dict(job) if job is not None else None

    def cancel_job(self, opt_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            ev = self._cancel_flags.get(opt_id)
            job = self._jobs.get(opt_id)
            if ev is None or job is None:
                return None
            ev.set()
            if job["status"] == "queued":
                job["status"] = "cancelled"
                job["message"] = "Cancelled while queued"
            return dict(job)
