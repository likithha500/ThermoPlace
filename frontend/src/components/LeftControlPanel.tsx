import React, { useState } from "react";
import {
  Bookmark,
  ChevronDown,
  ChevronRight,
  Cpu,
  Database,
  Flame,
  Play,
  RotateCcw,
  Save,
  Sliders,
  Square,
  Trash2,
  Zap,
} from "lucide-react";
import type {
  AlgorithmId,
  CheckpointInfo,
  DatasetInfo,
  FeatureSetId,
  SavedPreset,
  SimulationConfig,
} from "../types";

interface LeftControlPanelProps {
  config: SimulationConfig;
  datasets: DatasetInfo[];
  checkpoints: CheckpointInfo[];
  presets: SavedPreset[];
  isRunning: boolean;
  onChange: (next: SimulationConfig) => void;
  onRun: () => void;
  onCancel: () => void;
  onReset: () => void;
  onSavePreset: (name: string) => void;
  onDeletePreset: (id: string) => void;
}

interface SliderRowProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit?: string;
  accent?: "cyan" | "amber";
  onChange: (val: number) => void;
}

const SliderRow: React.FC<SliderRowProps> = ({
  label,
  value,
  min,
  max,
  step,
  unit,
  accent = "cyan",
  onChange,
}) => {
  const pct = Math.max(0, Math.min(100, ((value - min) / Math.max(1e-9, max - min)) * 100));
  const fillColor = accent === "amber" ? "#f59e0b" : "#22d3ee";

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-slate-300">{label}</span>
        {unit && <span className="font-mono text-[10px] text-slate-500">{unit}</span>}
      </div>
      <div className="flex items-center gap-2.5">
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
          className="dc-slider flex-1"
          style={{
            background: `linear-gradient(to right, ${fillColor} 0%, ${fillColor} ${pct}%, #2b3446 ${pct}%, #2b3446 100%)`,
          }}
        />
        <input
          type="number"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => {
            const parsed = Number(e.target.value);
            if (!Number.isNaN(parsed)) onChange(parsed);
          }}
          className="w-16 rounded border border-[#2f394b] bg-[#141923] px-1.5 py-0.5 text-right font-mono text-[11px] text-slate-100 focus:border-cyan-400 focus:outline-none"
        />
      </div>
    </div>
  );
};

export const LeftControlPanel: React.FC<LeftControlPanelProps> = ({
  config,
  datasets,
  checkpoints,
  presets,
  isRunning,
  onChange,
  onRun,
  onCancel,
  onReset,
  onSavePreset,
  onDeletePreset,
}) => {
  const [openSections, setOpenSections] = useState<Record<string, boolean>>({
    algorithm: true,
    workload: true,
    datacenter: true,
    thermal: true,
    energy: false,
  });
  const [showSaveModal, setShowSaveModal] = useState(false);
  const [presetName, setPresetName] = useState("");

  const toggle = (key: string) =>
    setOpenSections((prev) => ({ ...prev, [key]: !prev[key] }));

  const compatibleCheckpoints = checkpoints.filter(
    (c) => c.compatible_v2 && c.feature_set === config.feature_set
  );
  const incompatibleCount = checkpoints.length - compatibleCheckpoints.length;

  const update = (patch: Partial<SimulationConfig>) =>
    onChange({ ...config, ...patch });

  return (
    <aside className="flex h-full w-full flex-col border-r border-[#2c3547] bg-[#1a202c] lg:w-[305px] lg:flex-shrink-0">
      {/* Header + Presets */}
      <div className="border-b border-[#2c3547] px-3.5 py-2.5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Sliders className="h-4 w-4 text-cyan-400" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Simulation Controls
            </h2>
          </div>
          <span className="rounded bg-[#252d3d] px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
            {config.racks * config.hosts_per_rack} hosts
          </span>
        </div>

        {/* Saved Presets Quick Selector */}
        {presets.length > 0 && (
          <div className="mt-2 flex items-center gap-1.5">
            <Bookmark className="h-3.5 w-3.5 flex-shrink-0 text-slate-400" />
            <select
              defaultValue=""
              onChange={(e) => {
                const found = presets.find((p) => p.id === e.target.value);
                if (found) onChange(found.config);
              }}
              className="flex-1 rounded border border-[#2f394b] bg-[#141923] px-2 py-1 text-[11px] text-slate-200 focus:border-cyan-400 focus:outline-none"
            >
              <option value="" disabled>
                Load saved configuration...
              </option>
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {/* Scrollable Control Sections */}
      <div className="flex-1 space-y-1 overflow-y-auto px-3.5 py-2.5">
        {/* E. Algorithm Selection */}
        <section className="border-b border-[#262e3f] pb-2.5">
          <button
            type="button"
            onClick={() => toggle("algorithm")}
            className="flex w-full items-center justify-between py-1 text-left"
          >
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
              <Cpu className="h-3.5 w-3.5" /> Algorithm & Policy
            </span>
            {openSections.algorithm ? (
              <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
            )}
          </button>

          {openSections.algorithm && (
            <div className="mt-2 space-y-2.5">
              <div className="grid grid-cols-3 gap-1 rounded bg-[#141923] p-1">
                {(
                  [
                    ["first_fit", "First Fit"],
                    ["random_feasible", "Random"],
                    ["q_learning", "Q-Learn"],
                  ] as Array<[AlgorithmId, string]>
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => update({ algorithm: id })}
                    className={`rounded px-1.5 py-1 text-[11px] font-medium transition ${
                      config.algorithm === id
                        ? "bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/50"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {config.algorithm === "q_learning" && (
                <div className="space-y-2 rounded border border-[#262f40] bg-[#151a24] p-2">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="text-slate-400">Execution Mode</span>
                    <div className="flex gap-1">
                      <button
                        type="button"
                        onClick={() => update({ q_learning_mode: "eval" })}
                        className={`rounded px-2 py-0.5 text-[10px] font-semibold ${
                          config.q_learning_mode === "eval"
                            ? "bg-teal-500/25 text-teal-300 ring-1 ring-teal-500/50"
                            : "bg-[#1f2634] text-slate-400"
                        }`}
                      >
                        Evaluate
                      </button>
                      <button
                        type="button"
                        onClick={() => update({ q_learning_mode: "train" })}
                        className={`rounded px-2 py-0.5 text-[10px] font-semibold ${
                          config.q_learning_mode === "train"
                            ? "bg-orange-500/25 text-orange-300 ring-1 ring-orange-500/50"
                            : "bg-[#1f2634] text-slate-400"
                        }`}
                      >
                        Train + Eval
                      </button>
                    </div>
                  </div>

                  <label className="block space-y-1">
                    <span className="text-[10px] text-slate-400">
                      Q-Table Checkpoint ({compatibleCheckpoints.length} compatible v2.0)
                    </span>
                    <select
                      value={config.checkpoint_id || ""}
                      onChange={(e) =>
                        update({ checkpoint_id: e.target.value || null })
                      }
                      className="w-full rounded border border-[#2f394b] bg-[#121720] px-2 py-1 text-[11px] text-slate-200 focus:border-cyan-400 focus:outline-none"
                    >
                      <option value="">Fresh untrained Q-table</option>
                      {compatibleCheckpoints.map((ckpt) => (
                        <option key={ckpt.id} value={ckpt.id}>
                          {ckpt.id} ({ckpt.num_entries} states)
                        </option>
                      ))}
                    </select>
                    {incompatibleCount > 0 && (
                      <p className="text-[10px] text-slate-500">
                        {incompatibleCount} checkpoints hidden (schema/feature mismatch with{" "}
                        {config.feature_set}).
                      </p>
                    )}
                  </label>

                  {config.q_learning_mode === "train" && (
                    <div className="space-y-2 border-t border-[#252d3d] pt-2">
                      <SliderRow
                        label="Training Episodes"
                        value={config.episodes}
                        min={1}
                        max={30}
                        step={1}
                        accent="amber"
                        onChange={(v) => update({ episodes: Math.round(v) })}
                      />
                      <SliderRow
                        label="Learning Rate (alpha)"
                        value={config.learning_rate}
                        min={0.01}
                        max={0.5}
                        step={0.01}
                        onChange={(v) => update({ learning_rate: v })}
                      />
                      <SliderRow
                        label="Discount (gamma)"
                        value={config.discount_factor}
                        min={0.0}
                        max={0.99}
                        step={0.01}
                        onChange={(v) => update({ discount_factor: v })}
                      />
                      <SliderRow
                        label="Epsilon Decay"
                        value={config.epsilon_decay}
                        min={0.85}
                        max={0.999}
                        step={0.005}
                        onChange={(v) => update({ epsilon_decay: v })}
                      />
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </section>

        {/* A. Workload Settings */}
        <section className="border-b border-[#262e3f] pb-2.5">
          <button
            type="button"
            onClick={() => toggle("workload")}
            className="flex w-full items-center justify-between py-1 text-left"
          >
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
              <Database className="h-3.5 w-3.5" /> Workload Traces
            </span>
            {openSections.workload ? (
              <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
            )}
          </button>

          {openSections.workload && (
            <div className="mt-2 space-y-2.5">
              <label className="block space-y-1">
                <span className="text-[11px] text-slate-300">Bitbrains Dataset</span>
                <select
                  value={config.dataset_id}
                  onChange={(e) => update({ dataset_id: e.target.value })}
                  className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 text-[11px] text-slate-200 focus:border-cyan-400 focus:outline-none"
                >
                  {datasets.map((ds) => (
                    <option key={ds.id} value={ds.id}>
                      {ds.relative_path} ({ds.trace_count} traces)
                    </option>
                  ))}
                </select>
              </label>

              <SliderRow
                label="VM Traces"
                value={config.max_vms}
                min={5}
                max={1250}
                step={5}
                unit="VMs"
                onChange={(v) => update({ max_vms: Math.round(v) })}
              />
              <SliderRow
                label="Arrival Rate Weight"
                value={config.arrival_rate}
                min={0}
                max={10}
                step={0.5}
                unit="lambda"
                onChange={(v) => update({ arrival_rate: v })}
              />
              <SliderRow
                label="Simulation Duration"
                value={config.steps}
                min={20}
                max={1000}
                step={10}
                unit="steps"
                onChange={(v) => update({ steps: Math.round(v) })}
              />
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-slate-300">Random Seed</span>
                <input
                  type="number"
                  min={0}
                  max={999999}
                  value={config.seed}
                  onChange={(e) => update({ seed: Math.max(0, Number(e.target.value) || 0) })}
                  className="w-20 rounded border border-[#2f394b] bg-[#141923] px-2 py-0.5 text-right font-mono text-[11px] text-slate-100 focus:border-cyan-400 focus:outline-none"
                />
              </div>
            </div>
          )}
        </section>

        {/* B. Data Center Configuration */}
        <section className="border-b border-[#262e3f] pb-2.5">
          <button
            type="button"
            onClick={() => toggle("datacenter")}
            className="flex w-full items-center justify-between py-1 text-left"
          >
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
              <Database className="h-3.5 w-3.5" /> Data Center Topology
            </span>
            {openSections.datacenter ? (
              <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
            )}
          </button>

          {openSections.datacenter && (
            <div className="mt-2 space-y-2.5">
              <div className="grid grid-cols-2 gap-2 text-[11px]">
                <label className="space-y-1">
                  <span className="text-slate-300">Racks</span>
                  <input
                    type="number"
                    min={1}
                    max={50}
                    value={config.racks}
                    onChange={(e) => {
                      const racks = Math.max(1, Math.min(50, Number(e.target.value) || 1));
                      const maxPerRack = Math.floor(200 / racks);
                      update({
                        racks,
                        hosts_per_rack: Math.min(config.hosts_per_rack, maxPerRack),
                      });
                    }}
                    className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-300">Hosts / Rack</span>
                  <input
                    type="number"
                    min={1}
                    max={16}
                    value={config.hosts_per_rack}
                    onChange={(e) => {
                      const hpr = Math.max(1, Math.min(16, Number(e.target.value) || 1));
                      if (hpr * config.racks <= 200) {
                        update({ hosts_per_rack: hpr });
                      }
                    }}
                    className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 font-mono text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                  />
                </label>
              </div>

              <SliderRow
                label="Host CPU Capacity"
                value={config.cpu_per_host}
                min={4}
                max={64}
                step={2}
                unit="cores"
                onChange={(v) => update({ cpu_per_host: Math.round(v) })}
              />
              <SliderRow
                label="Host RAM Capacity"
                value={config.ram_per_host}
                min={16}
                max={256}
                step={8}
                unit="GB"
                onChange={(v) => update({ ram_per_host: Math.round(v) })}
              />
              <SliderRow
                label="Host Disk I/O Cap"
                value={config.disk_io_per_host}
                min={10000}
                max={500000}
                step={10000}
                unit="KB/s"
                onChange={(v) => update({ disk_io_per_host: v })}
              />

              <label className="block space-y-1">
                <span className="text-[11px] text-slate-300">Admission Feature Set</span>
                <select
                  value={config.feature_set}
                  onChange={(e) => update({ feature_set: e.target.value as FeatureSetId })}
                  className="w-full rounded border border-[#2f394b] bg-[#141923] px-2 py-1 text-[11px] text-slate-200 focus:border-cyan-400 focus:outline-none"
                >
                  <option value="cpu_ram">cpu_ram (CPU + RAM)</option>
                  <option value="cpu_ram_disk_read">cpu_ram_disk_read</option>
                  <option value="cpu_ram_disk_write">cpu_ram_disk_write</option>
                  <option value="cpu_ram_disk">cpu_ram_disk (CPU+RAM+Disk I/O)</option>
                </select>
              </label>
            </div>
          )}
        </section>

        {/* C. Thermal Settings */}
        <section className="border-b border-[#262e3f] pb-2.5">
          <button
            type="button"
            onClick={() => toggle("thermal")}
            className="flex w-full items-center justify-between py-1 text-left"
          >
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-orange-300">
              <Flame className="h-3.5 w-3.5" /> Thermal Model Options
            </span>
            {openSections.thermal ? (
              <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
            )}
          </button>

          {openSections.thermal && (
            <div className="mt-2 space-y-2.5">
              <SliderRow
                label="Ambient CRAH Temp"
                value={config.ambient_temp}
                min={15}
                max={35}
                step={0.5}
                unit="°C"
                onChange={(v) => update({ ambient_temp: v })}
              />
              <SliderRow
                label="Warm Threshold"
                value={config.warm_threshold}
                min={45}
                max={85}
                step={1}
                unit="°C"
                accent="amber"
                onChange={(v) =>
                  update({
                    warm_threshold: Math.min(v, config.hotspot_threshold - 1),
                  })
                }
              />
              <SliderRow
                label="Hotspot Threshold"
                value={config.hotspot_threshold}
                min={55}
                max={95}
                step={1}
                unit="°C"
                accent="amber"
                onChange={(v) =>
                  update({
                    hotspot_threshold: Math.max(v, config.warm_threshold + 1),
                  })
                }
              />
              <SliderRow
                label="Thermal Resistance (R_th)"
                value={config.thermal_resistance}
                min={0.05}
                max={0.30}
                step={0.01}
                unit="°C/W"
                accent="amber"
                onChange={(v) => update({ thermal_resistance: v })}
              />
              <SliderRow
                label="RC Time Constant (tau)"
                value={config.thermal_tau}
                min={1}
                max={20}
                step={0.5}
                unit="steps"
                onChange={(v) => update({ thermal_tau: v })}
              />
              <SliderRow
                label="Recirculation (alpha)"
                value={config.recirculation_alpha}
                min={0.0}
                max={0.01}
                step={0.0005}
                onChange={(v) => update({ recirculation_alpha: v })}
              />
              <SliderRow
                label="Rack Slot Penalty (beta)"
                value={config.slot_height_beta}
                min={0.0}
                max={2.0}
                step={0.1}
                unit="°C/slot"
                onChange={(v) => update({ slot_height_beta: v })}
              />
            </div>
          )}
        </section>

        {/* D. Energy / Power Settings */}
        <section className="pb-2">
          <button
            type="button"
            onClick={() => toggle("energy")}
            className="flex w-full items-center justify-between py-1 text-left"
          >
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-amber-400">
              <Zap className="h-3.5 w-3.5" /> Power Map Options
            </span>
            {openSections.energy ? (
              <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
            )}
          </button>

          {openSections.energy && (
            <div className="mt-2 space-y-2.5">
              <SliderRow
                label="Host Idle Power"
                value={config.idle_power_w}
                min={50}
                max={300}
                step={10}
                unit="W"
                accent="amber"
                onChange={(v) =>
                  update({
                    idle_power_w: v,
                    max_power_w: Math.max(config.max_power_w, v),
                  })
                }
              />
              <SliderRow
                label="Host Max Power"
                value={config.max_power_w}
                min={150}
                max={600}
                step={10}
                unit="W"
                accent="amber"
                onChange={(v) =>
                  update({ max_power_w: Math.max(v, config.idle_power_w) })
                }
              />
              <SliderRow
                label="Trace Step Interval"
                value={config.step_interval_minutes}
                min={1}
                max={15}
                step={1}
                unit="min/step"
                accent="amber"
                onChange={(v) => update({ step_interval_minutes: v })}
              />
            </div>
          )}
        </section>
      </div>

      {/* Save preset inline popover */}
      {showSaveModal && (
        <div className="border-t border-[#2c3547] bg-[#141923] px-3.5 py-2.5">
          <div className="flex items-center gap-1.5">
            <input
              type="text"
              placeholder="Preset name..."
              value={presetName}
              onChange={(e) => setPresetName(e.target.value)}
              className="flex-1 rounded border border-[#2f394b] bg-[#1c222e] px-2 py-1 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
            />
            <button
              type="button"
              onClick={() => {
                if (presetName.trim()) {
                  onSavePreset(presetName.trim());
                  setPresetName("");
                  setShowSaveModal(false);
                }
              }}
              className="rounded bg-cyan-600 px-2.5 py-1 text-xs font-semibold text-white hover:bg-cyan-500"
            >
              Save
            </button>
          </div>
          {presets.length > 0 && (
            <div className="mt-2 max-h-24 space-y-1 overflow-y-auto">
              {presets.map((p) => (
                <div
                  key={p.id}
                  className="flex items-center justify-between text-[11px] text-slate-400"
                >
                  <span className="truncate">{p.name}</span>
                  <button
                    type="button"
                    onClick={() => onDeletePreset(p.id)}
                    className="text-slate-500 hover:text-red-400"
                    title="Delete preset"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Sticky Footer Action Buttons */}
      <div className="border-t border-[#2c3547] bg-[#151a24] p-3">
        <div className="flex gap-2">
          {isRunning ? (
            <button
              type="button"
              onClick={onCancel}
              className="flex flex-1 items-center justify-center gap-2 rounded bg-red-600 px-3 py-2 text-xs font-semibold uppercase tracking-wide text-white shadow hover:bg-red-500"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              Cancel Job
            </button>
          ) : (
            <button
              type="button"
              onClick={onRun}
              className="flex flex-1 items-center justify-center gap-2 rounded bg-gradient-to-r from-orange-500 to-amber-500 px-3 py-2 text-xs font-semibold uppercase tracking-wide text-white shadow-[0_0_15px_rgba(249,115,22,0.35)] hover:from-orange-400 hover:to-amber-400"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              Run Simulation
            </button>
          )}
          <button
            type="button"
            onClick={onReset}
            title="Reset Parameters to Defaults"
            className="rounded border border-[#2f394b] bg-[#1c222e] px-2.5 py-2 text-slate-300 hover:border-slate-500 hover:text-white"
          >
            <RotateCcw className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => setShowSaveModal((s) => !s)}
            title="Save Configuration Preset"
            className="rounded border border-[#2f394b] bg-[#1c222e] px-2.5 py-2 text-slate-300 hover:border-cyan-500 hover:text-cyan-300"
          >
            <Save className="h-4 w-4" />
          </button>
        </div>
        <div className="mt-2 truncate font-mono text-[10px] text-slate-500">
          {config.algorithm} · {config.feature_set} · {config.max_vms} VMs · seed {config.seed}
        </div>
      </div>
    </aside>
  );
};
