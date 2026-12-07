import React, { useEffect, useState } from "react";
import {
  AlertCircle,
  FlaskConical,
  GitCompare,
  History,
  Home,
  Server,
} from "lucide-react";
import { api } from "./api";
import { ComparisonPage } from "./components/ComparisonPage";
import { DataCenterFloorPlan } from "./components/DataCenterFloorPlan";
import { HistoryPage } from "./components/HistoryPage";
import { LeftControlPanel } from "./components/LeftControlPanel";
import { OptimizationLabPage } from "./components/OptimizationLabPage";
import { RightTelemetryPanel } from "./components/RightTelemetryPanel";
import { SimulationChartsModal } from "./components/SimulationChartsModal";
import { TopModeBar } from "./components/TopModeBar";
import type {
  JobStatusResponse,
  MetaResponse,
  NavSection,
  SavedPreset,
  SimulationConfig,
  SimulationResult,
  VisualizationOptions,
} from "./types";

const FALLBACK_CONFIG: SimulationConfig = {
  dataset_id: "bitbrains_faststorage_2013_8",
  max_vms: 100,
  arrival_rate: 2.0,
  steps: 150,
  seed: 42,
  racks: 4,
  hosts_per_rack: 4,
  cpu_per_host: 16,
  ram_per_host: 64,
  disk_io_per_host: 100000,
  feature_set: "cpu_ram_disk",
  ambient_temp: 25.0,
  warm_threshold: 65.0,
  hotspot_threshold: 75.0,
  thermal_resistance: 0.13,
  thermal_tau: 5.0,
  recirculation_alpha: 0.003,
  slot_height_beta: 0.5,
  idle_power_w: 150.0,
  max_power_w: 350.0,
  step_interval_minutes: 5.0,
  algorithm: "q_learning",
  q_learning_mode: "eval",
  checkpoint_id: null,
  episodes: 5,
  learning_rate: 0.1,
  discount_factor: 0.95,
  initial_epsilon: 1.0,
  min_epsilon: 0.05,
  epsilon_decay: 0.995,
  reward_weights: {
    w_success: 10.0,
    w_reject: 10.0,
    w_util: 0.0,
    w_resource_balance: 1.5,
    w_overload: 2.5,
    overload_threshold: 0.85,
    w_energy: 1.0,
    w_temp: 4.0,
    w_temp_delta: 2.0,
    w_new_hotspot: 15.0,
    w_hotspot_active: 5.0,
    w_imbalance: 3.0,
    w_disk_penalty: 2.0,
    disk_saturation_threshold: 0.8,
  },
};

export function App() {
  const [nav, setNav] = useState<NavSection>("simulator");
  const [meta, setMeta] = useState<MetaResponse | null>(null);
  const [config, setConfig] = useState<SimulationConfig>(FALLBACK_CONFIG);
  const [presets, setPresets] = useState<SavedPreset[]>([]);
  const [activeJob, setActiveJob] = useState<JobStatusResponse<SimulationResult> | null>(null);
  const [activeResult, setActiveResult] = useState<SimulationResult | null>(null);
  const [showCharts, setShowCharts] = useState(false);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [apiError, setApiError] = useState<string | null>(null);

  const [vizOptions, setVizOptions] = useState<VisualizationOptions>({
    viewMode: "thermal",
    showOptionsPanel: false,
    tempMinC: 25,
    tempMaxC: 80,
    powerMinW: 150,
    powerMaxW: 350,
    blendIntensity: 0.85,
    showHostLabels: true,
    showUtilizationBars: true,
    pseudo3D: false,
  });

  const loadMetaAndPresets = async () => {
    try {
      const [m, p] = await Promise.all([api.getMeta(), api.getPresets()]);
      setMeta(m);
      setPresets(p.presets || []);
      setApiError(null);

      // Initialize default config with valid dataset & compatible v2 checkpoint if present
      const defaultCfg = { ...m.default_config };
      if (m.datasets.length > 0) {
        defaultCfg.dataset_id = m.datasets[0].id;
      }
      const bestCkpt = m.checkpoints.find(
        (c) =>
          c.compatible_v2 &&
          c.feature_set === defaultCfg.feature_set &&
          c.id.includes("checkpoint_ep50")
      );
      if (bestCkpt) {
        defaultCfg.checkpoint_id = bestCkpt.id;
      }
      setConfig(defaultCfg);
    } catch (err: any) {
      setApiError(
        `Unable to connect to ThermoPlace API (${err.message}). Make sure the FastAPI backend is running on port 8000.`
      );
    }
  };

  useEffect(() => {
    loadMetaAndPresets();
  }, []);

  // Poll active simulation job
  useEffect(() => {
    if (!activeJob || (activeJob.status !== "queued" && activeJob.status !== "running")) {
      return;
    }
    const timer = window.setInterval(async () => {
      try {
        const latest = await api.getSimulationStatus(activeJob.job_id);
        setActiveJob(latest);
        if (latest.status === "completed" && latest.result) {
          setActiveResult(latest.result);
        }
      } catch (err: any) {
        setApiError(err.message);
      }
    }, 450);
    return () => window.clearInterval(timer);
  }, [activeJob?.job_id, activeJob?.status]);

  const handleRunSimulation = async () => {
    setApiError(null);
    try {
      const job = await api.startSimulation(config);
      setActiveJob(job);
      if (job.status === "completed" && job.result) {
        setActiveResult(job.result);
      }
    } catch (err: any) {
      setApiError(err.message);
    }
  };

  const handleCancelSimulation = async () => {
    if (!activeJob) return;
    try {
      const updated = await api.cancelSimulation(activeJob.job_id);
      setActiveJob(updated);
    } catch (err: any) {
      setApiError(err.message);
    }
  };

  const handleResetParams = () => {
    if (meta) {
      const resetCfg = { ...meta.default_config };
      if (meta.datasets.length > 0) resetCfg.dataset_id = meta.datasets[0].id;
      setConfig(resetCfg);
    } else {
      setConfig(FALLBACK_CONFIG);
    }
  };

  const handleSavePreset = async (name: string) => {
    try {
      const res = await api.savePreset(name, "", config);
      setPresets((prev) => [res.preset, ...prev]);
    } catch (err: any) {
      setApiError(err.message);
    }
  };

  const handleDeletePreset = async (id: string) => {
    try {
      await api.deletePreset(id);
      setPresets((prev) => prev.filter((p) => p.id !== id));
    } catch (err: any) {
      setApiError(err.message);
    }
  };

  const isRunning =
    activeJob?.status === "queued" || activeJob?.status === "running";

  const navItems: Array<{ id: NavSection; label: string; icon: React.ReactNode }> = [
    { id: "simulator", label: "Monitor", icon: <Home className="h-4 w-4" /> },
    { id: "optimization", label: "Opt Lab", icon: <FlaskConical className="h-4 w-4" /> },
    { id: "comparison", label: "Compare", icon: <GitCompare className="h-4 w-4" /> },
    { id: "history", label: "History", icon: <History className="h-4 w-4" /> },
  ];

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#161b24] text-slate-200">
      {/* Error Notification Strip */}
      {apiError && (
        <div className="flex items-center justify-between border-b border-red-500/40 bg-red-950/70 px-4 py-1.5 text-xs text-red-200">
          <span className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 text-red-400" />
            {apiError}
          </span>
          <button
            type="button"
            onClick={() => setApiError(null)}
            className="rounded px-2 py-0.5 text-[11px] hover:bg-red-900/60"
          >
            Dismiss
          </button>
        </div>
      )}

      <div className="flex flex-1 overflow-hidden">
        {/* Far-Left Dark Icon Navigation Rail (matching reference image) */}
        <nav className="flex w-14 flex-shrink-0 flex-col items-center border-r border-[#2c3547] bg-[#111620] py-3">
          <div
            className="mb-5 flex h-9 w-9 items-center justify-center rounded border border-orange-500/40 bg-orange-500/15 text-orange-400"
            title="ThermoPlace Control Room"
          >
            <Server className="h-5 w-5" />
          </div>

          <div className="flex flex-1 flex-col gap-2">
            {navItems.map((item) => {
              const active = nav === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setNav(item.id)}
                  className={`flex w-12 flex-col items-center gap-1 rounded py-2 text-[9px] font-medium transition ${
                    active
                      ? "bg-[#1e2636] text-cyan-300 ring-1 ring-cyan-500/40"
                      : "text-slate-500 hover:bg-[#181e2a] hover:text-slate-300"
                  }`}
                >
                  {item.icon}
                  <span>{item.label}</span>
                </button>
              );
            })}
          </div>

          <div className="font-mono text-[9px] text-slate-600">v1.0</div>
        </nav>

        {/* Main Workspace Switcher */}
        {nav === "simulator" && (
          <div className="flex flex-1 flex-col overflow-hidden lg:flex-row">
            {/* LEFT PANEL — SIMULATION CONTROLS */}
            <LeftControlPanel
              config={config}
              datasets={meta?.datasets || []}
              checkpoints={meta?.checkpoints || []}
              presets={presets}
              isRunning={isRunning}
              onChange={(next) => {
                setConfig(next);
                setVizOptions((v) => ({
                  ...v,
                  tempMinC: next.ambient_temp,
                  tempMaxC: Math.max(next.hotspot_threshold + 5, 80),
                  powerMinW: next.idle_power_w,
                  powerMaxW: next.max_power_w,
                }));
              }}
              onRun={handleRunSimulation}
              onCancel={handleCancelSimulation}
              onReset={handleResetParams}
              onSavePreset={handleSavePreset}
              onDeletePreset={handleDeletePreset}
            />

            {/* CENTER PANEL — TOP MODE BAR + INTERACTIVE DATA CENTER FLOOR PLAN */}
            <div className="flex flex-1 flex-col overflow-hidden">
              <TopModeBar options={vizOptions} onChange={setVizOptions} />
              <DataCenterFloorPlan
                config={config}
                result={activeResult}
                options={vizOptions}
                isRunning={isRunning}
                progress={activeJob?.progress || 0}
                statusMessage={activeJob?.message || ""}
              />
            </div>

            {/* RIGHT PANEL — LIVE SIMULATION METRICS */}
            <RightTelemetryPanel
              config={config}
              result={activeResult}
              job={activeJob}
              onOpenCharts={() => setShowCharts(true)}
            />
          </div>
        )}

        {nav === "optimization" && (
          <OptimizationLabPage
            baseConfig={config}
            objectivesMeta={
              meta?.objectives || [
                { id: "energy_kwh", label: "Minimize Energy Consumption (kWh)", unit: "kWh" },
                { id: "thermal_imbalance", label: "Minimize Thermal Imbalance (sigma_T)", unit: "°C" },
                { id: "hotspot_events", label: "Minimize Hotspot Violations", unit: "events" },
                { id: "rejection_rate", label: "Minimize VM Rejection Rate", unit: "ratio" },
                { id: "resource_balance", label: "Balance CPU / RAM / Disk Utilization", unit: "std" },
              ]
            }
          />
        )}

        {nav === "comparison" && (
          <ComparisonPage
            baseConfig={config}
            checkpoints={meta?.checkpoints || []}
            preselectedIds={compareIds}
            onRefreshHistory={() => {}}
          />
        )}

        {nav === "history" && (
          <HistoryPage
            onReopenExperiment={(loaded) => {
              setActiveResult(loaded);
              setConfig(loaded.config);
              setActiveJob({
                job_id: loaded.exp_id,
                kind: "simulation",
                status: "completed",
                phase: "completed",
                progress: 1,
                message: "Loaded from experiment history",
                result: loaded,
              });
              setNav("simulator");
            }}
            onCompareSelected={(ids) => {
              setCompareIds(ids);
              setNav("comparison");
            }}
          />
        )}
      </div>

      {/* Step-by-step Charts Modal */}
      {showCharts && activeResult && (
        <SimulationChartsModal
          result={activeResult}
          onClose={() => setShowCharts(false)}
        />
      )}
    </div>
  );
}

export default App;
