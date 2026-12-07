import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  Award,
  CheckCircle2,
  FlaskConical,
  HelpCircle,
  Play,
  Square,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { api } from "../api";
import type {
  AlgorithmId,
  OptimizationJobResponse,
  OptimizationObjectiveId,
  OptimizationTrial,
  SimulationConfig,
} from "../types";

interface OptimizationLabPageProps {
  baseConfig: SimulationConfig;
  objectivesMeta: { id: OptimizationObjectiveId; label: string; unit: string }[];
}

function parseNumberList(raw: string, fallback: number[]): number[] {
  const nums = raw
    .split(",")
    .map((s) => Number(s.trim()))
    .filter((n) => !Number.isNaN(n) && Number.isFinite(n));
  return nums.length > 0 ? nums : fallback;
}

const ParamTip: React.FC<{ text: string }> = ({ text }) => (
  <span title={text} className="inline-flex cursor-help items-center text-slate-500 hover:text-cyan-300">
    <HelpCircle className="h-3 w-3" />
  </span>
);

export const OptimizationLabPage: React.FC<OptimizationLabPageProps> = ({
  baseConfig,
  objectivesMeta,
}) => {
  const [objectives, setObjectives] = useState<OptimizationObjectiveId[]>([
    "energy_kwh",
    "thermal_imbalance",
    "rejection_rate",
  ]);
  const [searchStrategy, setSearchStrategy] = useState<"grid" | "random">("grid");
  const [algorithm, setAlgorithm] = useState<AlgorithmId>("q_learning");

  // Comma-separated ranges
  const [lrText, setLrText] = useState("0.05, 0.1");
  const [gammaText, setGammaText] = useState("0.9, 0.95");
  const [epsText, setEpsText] = useState("1.0");
  const [decayText, setDecayText] = useState("0.99");
  const [wTempText, setWTempText] = useState("4.0");
  const [wImbalText, setWImbalText] = useState("3.0, 5.0");
  const [wHotspotText, setWHotspotText] = useState("15.0");
  const [wEnergyText, setWEnergyText] = useState("1.0");
  const [wBalanceText, setWBalanceText] = useState("1.5");
  const [wDiskText, setWDiskText] = useState("2.0");

  // Execution budget
  const [maxConfigs, setMaxConfigs] = useState(4);
  const [trainEpisodes, setTrainEpisodes] = useState(3);
  const [evalSeedsText, setEvalSeedsText] = useState("101, 102");
  const [vmCount, setVmCount] = useState(Math.min(50, baseConfig.max_vms));
  const [steps, setSteps] = useState(Math.min(100, baseConfig.steps));

  const [activeJob, setActiveJob] = useState<OptimizationJobResponse | null>(null);
  const [pastList, setPastList] = useState<any[]>([]);
  const [selectedTrial, setSelectedTrial] = useState<OptimizationTrial | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadPast = async () => {
    try {
      const res = await api.listOptimizations();
      setPastList(res.optimizations || []);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadPast();
  }, []);

  // Poll running optimization job
  useEffect(() => {
    if (!activeJob || (activeJob.status !== "queued" && activeJob.status !== "running")) {
      return;
    }
    const timer = window.setInterval(async () => {
      try {
        const latest = await api.getOptimizationStatus(activeJob.opt_id);
        setActiveJob(latest);
        if (latest.status === "completed" || latest.status === "failed" || latest.status === "cancelled") {
          loadPast();
        }
      } catch (err: any) {
        setErrorMsg(err.message);
      }
    }, 1000);
    return () => window.clearInterval(timer);
  }, [activeJob?.opt_id, activeJob?.status]);

  const lrs = parseNumberList(lrText, [0.1]);
  const gammas = parseNumberList(gammaText, [0.95]);
  const epsilons = parseNumberList(epsText, [1.0]);
  const decays = parseNumberList(decayText, [0.99]);
  const wTemps = parseNumberList(wTempText, [4.0]);
  const wImbals = parseNumberList(wImbalText, [3.0]);
  const wHotspots = parseNumberList(wHotspotText, [15.0]);
  const wEnergies = parseNumberList(wEnergyText, [1.0]);
  const wBalances = parseNumberList(wBalanceText, [1.5]);
  const wDisks = parseNumberList(wDiskText, [2.0]);
  const evalSeeds = parseNumberList(evalSeedsText, [101, 102]).map((x) => Math.round(x));

  const rawGridSize =
    algorithm !== "q_learning"
      ? 1
      : lrs.length *
        gammas.length *
        epsilons.length *
        decays.length *
        wTemps.length *
        wImbals.length *
        wHotspots.length *
        wEnergies.length *
        wBalances.length *
        wDisks.length;

  const actualConfigs = Math.min(maxConfigs, rawGridSize);
  const estTotalSimRuns =
    actualConfigs * ((algorithm === "q_learning" ? trainEpisodes : 0) + evalSeeds.length);

  const toggleObjective = (obj: OptimizationObjectiveId) => {
    setObjectives((prev) =>
      prev.includes(obj)
        ? prev.length > 1
          ? prev.filter((x) => x !== obj)
          : prev
        : [...prev, obj]
    );
  };

  const handleLaunch = async () => {
    setErrorMsg(null);
    setSelectedTrial(null);
    try {
      const payload = {
        search_strategy: searchStrategy,
        objectives,
        algorithm,
        base_config: {
          ...baseConfig,
          max_vms: vmCount,
          steps,
          algorithm,
        },
        learning_rates: lrs,
        discount_factors: gammas,
        initial_epsilons: epsilons,
        epsilon_decays: decays,
        w_temp_values: wTemps,
        w_imbalance_values: wImbals,
        w_new_hotspot_values: wHotspots,
        w_energy_values: wEnergies,
        w_resource_balance_values: wBalances,
        w_disk_penalty_values: wDisks,
        max_configurations: maxConfigs,
        train_episodes: trainEpisodes,
        train_seed: baseConfig.seed,
        eval_seeds: evalSeeds,
      };
      const job = await api.startOptimization(payload);
      setActiveJob(job);
    } catch (err: any) {
      setErrorMsg(err.message);
    }
  };

  const handleCancel = async () => {
    if (!activeJob) return;
    try {
      const updated = await api.cancelOptimization(activeJob.opt_id);
      setActiveJob(updated);
    } catch (err: any) {
      setErrorMsg(err.message);
    }
  };

  const isRunning =
    activeJob?.status === "queued" || activeJob?.status === "running";

  const paretoPoints = (activeJob?.trials || []).filter((t) => t.pareto_optimal).map((t) => ({
    ...t.metrics,
    trial_id: t.trial_id,
    acceptance_pct: t.metrics.acceptance_rate * 100,
  }));

  const dominatedPoints = (activeJob?.trials || []).filter((t) => !t.pareto_optimal).map((t) => ({
    ...t.metrics,
    trial_id: t.trial_id,
    acceptance_pct: t.metrics.acceptance_rate * 100,
  }));

  return (
    <div className="flex flex-1 flex-col overflow-hidden bg-[#161b24]">
      {/* Page Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#2c3547] bg-[#191f2b] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <FlaskConical className="h-5 w-5 text-orange-400" />
          <div>
            <h1 className="text-sm font-bold text-white">
              Optimization Lab — Multi-Objective Parameter & Reward Search
            </h1>
            <p className="text-[11px] text-slate-400">
              Separates training runs (seed {baseConfig.seed}) from greedy multi-seed evaluation to identify Pareto-optimal trade-offs.
            </p>
          </div>
        </div>

        {pastList.length > 0 && (
          <select
            value={activeJob?.opt_id || ""}
            onChange={async (e) => {
              if (!e.target.value) return;
              try {
                const detail = await api.getOptimizationStatus(e.target.value);
                setActiveJob(detail);
              } catch (err: any) {
                setErrorMsg(err.message);
              }
            }}
            className="rounded border border-[#2f394b] bg-[#141923] px-2.5 py-1.5 text-xs text-slate-200 focus:border-cyan-400 focus:outline-none"
          >
            <option value="">Open saved optimization run ({pastList.length})...</option>
            {pastList.map((item) => (
              <option key={item.opt_id} value={item.opt_id}>
                {item.name} ({item.completed_trials}/{item.total_trials} · {item.pareto_count} Pareto)
              </option>
            ))}
          </select>
        )}
      </div>

      {/* Main Split Content */}
      <div className="flex flex-1 flex-col overflow-hidden lg:flex-row">
        {/* Left Configurator */}
        <div className="w-full space-y-4 overflow-y-auto border-b border-[#2c3547] bg-[#1a202c] p-4 lg:w-[370px] lg:border-b-0 lg:border-r">
          {/* A. Objectives */}
          <div className="space-y-2">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
              A. Optimization Objectives
            </h3>
            <div className="space-y-1.5 rounded border border-[#283142] bg-[#141923] p-2.5">
              {objectivesMeta.map((obj) => (
                <label
                  key={obj.id}
                  className="flex cursor-pointer items-center gap-2 text-xs text-slate-200"
                >
                  <input
                    type="checkbox"
                    checked={objectives.includes(obj.id)}
                    onChange={() => toggleObjective(obj.id)}
                    className="rounded border-slate-600 bg-slate-800 text-cyan-500"
                  />
                  <span>{obj.label}</span>
                </label>
              ))}
            </div>
          </div>

          {/* C. Search Conditions */}
          <div className="space-y-2">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
              B. Experiment & Evaluation Scope
            </h3>
            <div className="grid grid-cols-2 gap-2 text-xs">
              <label className="space-y-1">
                <span className="text-[10px] text-slate-400">Algorithm</span>
                <select
                  value={algorithm}
                  onChange={(e) => setAlgorithm(e.target.value as AlgorithmId)}
                  className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 text-xs text-slate-100"
                >
                  <option value="q_learning">Q-Learning</option>
                  <option value="first_fit">First Fit</option>
                  <option value="random_feasible">Random Feasible</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[10px] text-slate-400">Search Strategy</span>
                <select
                  value={searchStrategy}
                  onChange={(e) => setSearchStrategy(e.target.value as "grid" | "random")}
                  className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 text-xs text-slate-100"
                >
                  <option value="grid">Grid Search</option>
                  <option value="random">Random Search</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[10px] text-slate-400">VM Workload Size</span>
                <input
                  type="number"
                  min={10}
                  max={500}
                  value={vmCount}
                  onChange={(e) => setVmCount(Math.max(10, Number(e.target.value) || 50))}
                  className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[10px] text-slate-400">Steps / Run</span>
                <input
                  type="number"
                  min={20}
                  max={500}
                  value={steps}
                  onChange={(e) => setSteps(Math.max(20, Number(e.target.value) || 100))}
                  className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[10px] text-slate-400">Max Configs (cap 16)</span>
                <input
                  type="number"
                  min={1}
                  max={16}
                  value={maxConfigs}
                  onChange={(e) => setMaxConfigs(Math.max(1, Math.min(16, Number(e.target.value) || 4)))}
                  className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[10px] text-slate-400">Train Episodes / Config</span>
                <input
                  type="number"
                  min={1}
                  max={25}
                  value={trainEpisodes}
                  onChange={(e) => setTrainEpisodes(Math.max(1, Math.min(25, Number(e.target.value) || 3)))}
                  className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100"
                />
              </label>
            </div>
            <label className="block space-y-1 text-xs">
              <span className="text-[10px] text-slate-400">
                Eval Seeds (comma-separated, distinct from train seed {baseConfig.seed})
              </span>
              <input
                type="text"
                value={evalSeedsText}
                onChange={(e) => setEvalSeedsText(e.target.value)}
                className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100"
              />
            </label>
          </div>

          {/* C. Tunable Q-Learning Parameters */}
          {algorithm === "q_learning" && (
            <div className="space-y-2">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-amber-300">
                C. Tunable Hyperparameters & Reward Weights
              </h3>
              <div className="grid grid-cols-2 gap-2 text-xs">
                <label className="space-y-1">
                  <span className="flex items-center gap-1 text-[10px] text-slate-400">
                    Alpha (LR)
                    <ParamTip text="Bellman update step size alpha in (0, 1]. Higher adapts faster but may oscillate." />
                  </span>
                  <input
                    type="text"
                    value={lrText}
                    onChange={(e) => setLrText(e.target.value)}
                    className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100"
                  />
                </label>
                <label className="space-y-1">
                  <span className="flex items-center gap-1 text-[10px] text-slate-400">
                    Gamma (Discount)
                    <ParamTip text="Weight on future state Q-values in [0, 0.999]. Higher values forward-plan host thermal headroom." />
                  </span>
                  <input
                    type="text"
                    value={gammaText}
                    onChange={(e) => setGammaText(e.target.value)}
                    className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100"
                  />
                </label>
                <label className="space-y-1">
                  <span className="flex items-center gap-1 text-[10px] text-slate-400">
                    Initial Epsilon
                    <ParamTip text="Starting random exploration probability before epsilon decay." />
                  </span>
                  <input
                    type="text"
                    value={epsText}
                    onChange={(e) => setEpsText(e.target.value)}
                    className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100"
                  />
                </label>
                <label className="space-y-1">
                  <span className="flex items-center gap-1 text-[10px] text-slate-400">
                    Epsilon Decay
                    <ParamTip text="Multiplicative decay factor applied to epsilon after each training episode." />
                  </span>
                  <input
                    type="text"
                    value={decayText}
                    onChange={(e) => setDecayText(e.target.value)}
                    className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100"
                  />
                </label>
                <label className="space-y-1">
                  <span className="flex items-center gap-1 text-[10px] text-slate-400">
                    w_temp
                    <ParamTip text="Penalty weight proportional to normalized host temperature elevation above ambient." />
                  </span>
                  <input
                    type="text"
                    value={wTempText}
                    onChange={(e) => setWTempText(e.target.value)}
                    className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100"
                  />
                </label>
                <label className="space-y-1">
                  <span className="flex items-center gap-1 text-[10px] text-slate-400">
                    w_imbalance
                    <ParamTip text="Penalty/bonus weight for change in spatial temperature std(T) across hosts." />
                  </span>
                  <input
                    type="text"
                    value={wImbalText}
                    onChange={(e) => setWImbalText(e.target.value)}
                    className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100"
                  />
                </label>
                <label className="space-y-1">
                  <span className="flex items-center gap-1 text-[10px] text-slate-400">
                    w_new_hotspot
                    <ParamTip text="Severe penalty applied when a placement pushes a host past hotspot_threshold_c." />
                  </span>
                  <input
                    type="text"
                    value={wHotspotText}
                    onChange={(e) => setWHotspotText(e.target.value)}
                    className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100"
                  />
                </label>
                <label className="space-y-1">
                  <span className="flex items-center gap-1 text-[10px] text-slate-400">
                    w_energy
                    <ParamTip text="Penalty on incremental host power draw / waking an idle server." />
                  </span>
                  <input
                    type="text"
                    value={wEnergyText}
                    onChange={(e) => setWEnergyText(e.target.value)}
                    className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100"
                  />
                </label>
                <label className="space-y-1">
                  <span className="flex items-center gap-1 text-[10px] text-slate-400">
                    w_resource_balance
                    <ParamTip text="Penalizes skewed CPU/RAM/Disk ratios on a host to reduce fragmentation." />
                  </span>
                  <input
                    type="text"
                    value={wBalanceText}
                    onChange={(e) => setWBalanceText(e.target.value)}
                    className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100"
                  />
                </label>
                <label className="space-y-1">
                  <span className="flex items-center gap-1 text-[10px] text-slate-400">
                    w_disk_penalty
                    <ParamTip text="Extra saturation penalty when host disk utilization exceeds threshold." />
                  </span>
                  <input
                    type="text"
                    value={wDiskText}
                    onChange={(e) => setWDiskText(e.target.value)}
                    className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100"
                  />
                </label>
              </div>
            </div>
          )}

          {/* Pre-execution Workload Estimate & Launch */}
          <div className="rounded border border-[#2c3547] bg-[#141923] p-3 text-xs">
            <div className="flex justify-between text-[11px] text-slate-400">
              <span>Candidate Space:</span>
              <span className="font-mono text-slate-200">{rawGridSize} combinations</span>
            </div>
            <div className="mt-1 flex justify-between text-[11px] text-slate-400">
              <span>Configs to Evaluate:</span>
              <span className="font-mono text-cyan-300">{actualConfigs}</span>
            </div>
            <div className="mt-1 flex justify-between text-[11px] text-slate-400">
              <span>Total Sim Episodes:</span>
              <span className="font-mono text-amber-300">{estTotalSimRuns} runs</span>
            </div>

            {errorMsg && (
              <div className="mt-2 rounded border border-red-500/40 bg-red-500/10 p-2 text-[11px] text-red-300">
                {errorMsg}
              </div>
            )}

            <div className="mt-3">
              {isRunning ? (
                <button
                  type="button"
                  onClick={handleCancel}
                  className="flex w-full items-center justify-center gap-2 rounded bg-red-600 px-3 py-2 text-xs font-semibold text-white hover:bg-red-500"
                >
                  <Square className="h-3.5 w-3.5 fill-current" /> Cancel Search
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handleLaunch}
                  className="flex w-full items-center justify-center gap-2 rounded bg-gradient-to-r from-orange-500 to-amber-500 px-3 py-2 text-xs font-semibold text-white hover:from-orange-400 hover:to-amber-400"
                >
                  <Play className="h-3.5 w-3.5 fill-current" /> Run Parameter Search
                </button>
              )}
            </div>
          </div>
        </div>

        {/* Right Optimization Results */}
        <div className="flex-1 space-y-4 overflow-y-auto p-5">
          {!activeJob ? (
            <div className="flex h-full flex-col items-center justify-center rounded border border-dashed border-[#2d3648] bg-[#1a202c]/40 p-8 text-center">
              <FlaskConical className="h-10 w-10 text-orange-400/70" />
              <h2 className="mt-3 text-sm font-semibold text-slate-200">
                Configure Search Space & Objectives
              </h2>
              <p className="mt-1 max-w-md text-xs text-slate-400">
                Select optimization objectives and enter comma-separated parameter values on the left. Each configuration trains independently and is evaluated on unseen seeds to chart the Pareto frontier.
              </p>
            </div>
          ) : (
            <>
              {/* Progress & Trade-off Banner */}
              <div className="flex flex-wrap items-center justify-between gap-3 rounded border border-[#2c3547] bg-[#1a202c] p-3.5">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-xs font-bold text-white">
                      {activeJob.name}
                    </span>
                    <span className="rounded bg-cyan-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase text-cyan-300">
                      {activeJob.status}
                    </span>
                  </div>
                  <p className="mt-1 font-mono text-[11px] text-slate-400">
                    {activeJob.message} ({activeJob.completed_trials}/{activeJob.total_trials} configs)
                  </p>
                </div>

                <div className="w-56">
                  <div className="h-2 w-full overflow-hidden rounded-full bg-[#262e3f]">
                    <div
                      className="h-full bg-gradient-to-r from-cyan-500 to-orange-500 transition-all"
                      style={{ width: `${Math.round(activeJob.progress * 100)}%` }}
                    />
                  </div>
                </div>
              </div>

              <div className="flex items-start gap-2 rounded border border-amber-500/30 bg-amber-500/10 px-3.5 py-2 text-xs text-amber-200">
                <AlertTriangle className="mt-0.5 h-4 w-4 flex-shrink-0 text-amber-400" />
                <span>{activeJob.tradeoff_disclaimer}</span>
              </div>

              {/* Per-Objective Best Cards */}
              {Object.keys(activeJob.best_per_objective || {}).length > 0 && (
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
                  {Object.entries(activeJob.best_per_objective).map(([objId, info]) => (
                    <div
                      key={objId}
                      className="rounded border border-[#2c3547] bg-[#1a202c] p-3"
                    >
                      <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-slate-400">
                        <span>Best {objId.replace("_", " ")}</span>
                        <Award className="h-3.5 w-3.5 text-emerald-400" />
                      </div>
                      <div className="mt-1 font-mono text-base font-bold text-emerald-300">
                        {typeof info.value === "number" ? info.value.toFixed(4) : info.value}
                      </div>
                      <div className="mt-1 font-mono text-[10px] text-slate-400">
                        {info.trial_id} · a={info.params.alpha}, g={info.params.gamma}, w_imb={info.params.w_imbalance}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {/* Trade-off Scatter Charts */}
              {activeJob.trials.length > 0 && (
                <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
                  <div className="rounded border border-[#2c3547] bg-[#1a202c] p-3.5">
                    <h3 className="mb-2 text-xs font-semibold text-cyan-300">
                      Energy Consumption (kWh) vs Thermal Imbalance (std °C)
                    </h3>
                    <div className="h-60">
                      <ResponsiveContainer width="100%" height="100%">
                        <ScatterChart>
                          <CartesianGrid stroke="#273042" strokeDasharray="3 3" />
                          <XAxis
                            type="number"
                            dataKey="energy_kwh"
                            name="Energy (kWh)"
                            stroke="#94a3b8"
                            fontSize={10}
                            domain={["auto", "auto"]}
                          />
                          <YAxis
                            type="number"
                            dataKey="average_thermal_imbalance_std"
                            name="Imbalance (°C)"
                            stroke="#94a3b8"
                            fontSize={10}
                            domain={["auto", "auto"]}
                          />
                          <ZAxis range={[60, 120]} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#141923",
                              border: "1px solid #334155",
                              fontSize: "11px",
                            }}
                          />
                          <Legend wrapperStyle={{ fontSize: "11px" }} />
                          <Scatter name="Dominated" data={dominatedPoints} fill="#64748b" />
                          <Scatter name="Pareto-Optimal" data={paretoPoints} fill="#22d3ee" />
                        </ScatterChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="rounded border border-[#2c3547] bg-[#1a202c] p-3.5">
                    <h3 className="mb-2 text-xs font-semibold text-orange-300">
                      VM Acceptance Rate (%) vs Energy Consumption (kWh)
                    </h3>
                    <div className="h-60">
                      <ResponsiveContainer width="100%" height="100%">
                        <ScatterChart>
                          <CartesianGrid stroke="#273042" strokeDasharray="3 3" />
                          <XAxis
                            type="number"
                            dataKey="energy_kwh"
                            name="Energy (kWh)"
                            stroke="#94a3b8"
                            fontSize={10}
                            domain={["auto", "auto"]}
                          />
                          <YAxis
                            type="number"
                            dataKey="acceptance_pct"
                            name="Acceptance (%)"
                            stroke="#94a3b8"
                            fontSize={10}
                            domain={["auto", "auto"]}
                          />
                          <ZAxis range={[60, 120]} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#141923",
                              border: "1px solid #334155",
                              fontSize: "11px",
                            }}
                          />
                          <Legend wrapperStyle={{ fontSize: "11px" }} />
                          <Scatter name="Dominated" data={dominatedPoints} fill="#64748b" />
                          <Scatter name="Pareto-Optimal" data={paretoPoints} fill="#f97316" />
                        </ScatterChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>
              )}

              {/* Ranked Experiment Table */}
              {activeJob.trials.length > 0 && (
                <div className="rounded border border-[#2c3547] bg-[#1a202c]">
                  <div className="border-b border-[#2c3547] px-4 py-2.5 text-xs font-semibold text-slate-200">
                    Configuration Ranking (Click any row for full configuration & seed breakdown)
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left font-mono text-[11px]">
                      <thead className="border-b border-[#2a3344] bg-[#141923] text-[10px] text-slate-400">
                        <tr>
                          <th className="px-3 py-2">Rank</th>
                          <th className="px-3 py-2">Trial</th>
                          <th className="px-3 py-2">Pareto</th>
                          <th className="px-3 py-2">Parameters</th>
                          <th className="px-3 py-2">Accept %</th>
                          <th className="px-3 py-2">Energy (kWh)</th>
                          <th className="px-3 py-2">Imbal (°C)</th>
                          <th className="px-3 py-2">Hotspots</th>
                          <th className="px-3 py-2">Reward</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#252d3e]">
                        {activeJob.trials
                          .slice()
                          .sort((a, b) => a.rank - b.rank)
                          .map((t) => (
                            <tr
                              key={t.trial_id}
                              onClick={() => setSelectedTrial(t)}
                              className={`cursor-pointer transition hover:bg-[#232b3b] ${
                                selectedTrial?.trial_id === t.trial_id ? "bg-[#243044]" : ""
                              }`}
                            >
                              <td className="px-3 py-2 font-bold text-slate-200">#{t.rank}</td>
                              <td className="px-3 py-2 text-cyan-300">{t.trial_id}</td>
                              <td className="px-3 py-2">
                                {t.pareto_optimal ? (
                                  <span className="inline-flex items-center gap-1 rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-300">
                                    <CheckCircle2 className="h-3 w-3" /> Pareto
                                  </span>
                                ) : (
                                  <span className="text-slate-500">—</span>
                                )}
                              </td>
                              <td className="px-3 py-2 text-slate-300">
                                a={t.params.alpha}, g={t.params.gamma}, w_imb={t.params.w_imbalance}
                              </td>
                              <td className="px-3 py-2 text-emerald-300">
                                {(t.metrics.acceptance_rate * 100).toFixed(2)}%
                              </td>
                              <td className="px-3 py-2 text-amber-300">
                                {t.metrics.energy_kwh.toFixed(4)}
                              </td>
                              <td className="px-3 py-2 text-cyan-300">
                                {t.metrics.average_thermal_imbalance_std.toFixed(3)}
                              </td>
                              <td className="px-3 py-2 text-orange-300">
                                {t.metrics.cumulative_hotspot_events}
                              </td>
                              <td className="px-3 py-2 text-slate-200">
                                {t.metrics.cumulative_reward.toFixed(2)}
                              </td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Selected Trial Inspector */}
              {selectedTrial && (
                <div className="rounded border border-cyan-500/40 bg-[#151b26] p-4 text-xs">
                  <div className="flex items-center justify-between border-b border-[#2a3344] pb-2">
                    <span className="font-mono font-bold text-cyan-300">
                      Trial Detail — {selectedTrial.trial_id} (Rank #{selectedTrial.rank})
                    </span>
                    {selectedTrial.checkpoint_ref && (
                      <span className="font-mono text-[10px] text-slate-400">
                        Checkpoint: {selectedTrial.checkpoint_ref}
                      </span>
                    )}
                  </div>
                  <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-5">
                    {Object.entries(selectedTrial.params).map(([k, v]) => (
                      <div key={k} className="rounded bg-[#1b2230] px-2.5 py-1.5 font-mono">
                        <div className="text-[10px] text-slate-400">{k}</div>
                        <div className="text-xs font-semibold text-white">{v}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
