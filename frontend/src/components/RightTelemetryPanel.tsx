import React, { useState } from "react";
import {
  Activity,
  BarChart3,
  Cpu,
  Flame,
  Info,
  Zap,
} from "lucide-react";
import {
  Area,
  AreaChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { JobStatusResponse, SimulationConfig, SimulationResult } from "../types";

interface RightTelemetryPanelProps {
  config: SimulationConfig;
  result: SimulationResult | null;
  job: JobStatusResponse<SimulationResult> | null;
  onOpenCharts: () => void;
}

const LedMeter: React.FC<{ ratio: number; tone?: "cyan" | "amber" | "green" | "red" }> = ({
  ratio,
  tone = "cyan",
}) => {
  const segments = 14;
  const filled = Math.round(Math.max(0, Math.min(1, ratio)) * segments);
  const activeColor =
    tone === "red"
      ? "bg-red-500"
      : tone === "amber"
      ? "bg-amber-400"
      : tone === "green"
      ? "bg-emerald-400"
      : "bg-cyan-400";

  return (
    <div className="flex items-center gap-[2px]">
      {Array.from({ length: segments }).map((_, idx) => (
        <span
          key={idx}
          className={`h-2 w-[3px] rounded-[1px] ${
            idx < filled ? activeColor : "bg-[#2a3345]"
          }`}
        />
      ))}
    </div>
  );
};

interface KpiRowProps {
  label: string;
  value: string;
  ratio?: number;
  tone?: "cyan" | "amber" | "green" | "red";
  valueColor?: string;
}

const KpiRow: React.FC<KpiRowProps> = ({
  label,
  value,
  ratio,
  tone = "cyan",
  valueColor = "text-slate-100",
}) => (
  <div className="flex items-center justify-between gap-2 border-b border-[#252d3e] py-1.5 text-[11px] last:border-b-0">
    <span className="truncate text-slate-400">{label}</span>
    <div className="flex items-center gap-2">
      {ratio !== undefined && <LedMeter ratio={ratio} tone={tone} />}
      <span className={`min-w-[66px] text-right font-mono font-semibold ${valueColor}`}>
        {value}
      </span>
    </div>
  </div>
);

export const RightTelemetryPanel: React.FC<RightTelemetryPanelProps> = ({
  config,
  result,
  job,
  onOpenCharts,
}) => {
  const [tab, setTab] = useState<"all" | "racks">("all");
  const s = result?.summary;

  const totalHosts = (result ? result.hosts.length : config.racks * config.hosts_per_rack);
  const maxPossiblePowerW = totalHosts * config.max_power_w;
  const avgPowerW = s ? s.average_total_power_w : 0;
  const gaugeRatio = maxPossiblePowerW > 0 ? Math.min(1, avgPowerW / maxPossiblePowerW) : 0;

  // Semi-circular arc SVG math (radius 64, sweep 200 degrees)
  const arcRadius = 62;
  const arcLen = Math.PI * arcRadius;
  const dashOffset = arcLen * (1 - gaugeRatio);

  const jobStatus = job?.status || (result ? "completed" : "idle");
  const statusPillColor =
    jobStatus === "running" || jobStatus === "queued"
      ? "bg-cyan-500/15 text-cyan-300 border-cyan-500/40"
      : jobStatus === "completed"
      ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/40"
      : jobStatus === "failed"
      ? "bg-red-500/15 text-red-400 border-red-500/40"
      : jobStatus === "cancelled"
      ? "bg-amber-500/15 text-amber-300 border-amber-500/40"
      : "bg-slate-700/40 text-slate-400 border-slate-600/40";

  return (
    <aside className="flex h-full w-full flex-col border-l border-[#2c3547] bg-[#1a202c] lg:w-[330px] lg:flex-shrink-0">
      {/* Top Status & Timeline Sparkline Header (matching top-right reference panel) */}
      <div className="border-b border-[#2c3547] bg-[#151a24] px-3.5 py-2.5">
        <div className="flex items-center justify-between">
          <div>
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Live Simulation Metrics
            </div>
            <div className="mt-0.5 flex items-center gap-2">
              <span className="font-mono text-xs font-bold text-white">
                {s ? s.algorithm : config.algorithm}
              </span>
              <span
                className={`rounded border px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase ${statusPillColor}`}
              >
                {jobStatus}
              </span>
            </div>
          </div>

          {result && (
            <button
              type="button"
              onClick={onOpenCharts}
              className="flex items-center gap-1 rounded border border-cyan-500/40 bg-cyan-500/10 px-2 py-1 text-[10px] font-semibold text-cyan-300 hover:bg-cyan-500/20"
            >
              <BarChart3 className="h-3 w-3" />
              Charts
            </button>
          )}
        </div>

        {/* Step thermal sparkline or empty placeholder */}
        <div className="mt-2 h-16 w-full rounded border border-[#242c3d] bg-[#11151d] px-1 pt-1">
          {result && result.timeseries.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={result.timeseries}>
                <defs>
                  <linearGradient id="tempSpark" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#f97316" stopOpacity={0.55} />
                    <stop offset="95%" stopColor="#f97316" stopOpacity={0.0} />
                  </linearGradient>
                </defs>
                <XAxis dataKey="time_step" hide />
                <YAxis domain={["auto", "auto"]} hide />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#141923",
                    border: "1px solid #2e384b",
                    fontSize: "10px",
                    padding: "4px 6px",
                  }}
                  formatter={(v: number) => [`${Number(v).toFixed(2)} °C`, "Max Temp"]}
                  labelFormatter={(l) => `Step ${l}`}
                />
                <Area
                  type="monotone"
                  dataKey="max_temp_c"
                  stroke="#fb923c"
                  strokeWidth={1.6}
                  fill="url(#tempSpark)"
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <div className="flex h-full items-center justify-center font-mono text-[10px] text-slate-600">
              Max Temp Trajectory (run simulation)
            </div>
          )}
        </div>
      </div>

      {/* Empty State Banner when no results exist yet */}
      {!s ? (
        <div className="flex flex-1 flex-col items-center justify-center p-6 text-center">
          <div className="flex h-12 w-12 items-center justify-center rounded-full border border-[#2f394b] bg-[#141923] text-cyan-400">
            <Activity className="h-6 w-6" />
          </div>
          <h3 className="mt-3 text-sm font-semibold text-slate-200">
            No Simulation Results Yet
          </h3>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
            Configure Bitbrains workload size, topology, thermal model, and algorithm in the left panel, then click{" "}
            <span className="font-semibold text-orange-400">Run Simulation</span>.
          </p>
          {job && (job.status === "queued" || job.status === "running") && (
            <div className="mt-4 w-full rounded border border-cyan-500/30 bg-[#141923] p-3 text-left">
              <div className="flex justify-between font-mono text-[11px] text-cyan-300">
                <span>{job.phase}</span>
                <span>{Math.round(job.progress * 100)}%</span>
              </div>
              <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[#242c3d]">
                <div
                  className="h-full bg-cyan-400 transition-all"
                  style={{ width: `${Math.round(job.progress * 100)}%` }}
                />
              </div>
              <p className="mt-1.5 font-mono text-[10px] text-slate-400">{job.message}</p>
            </div>
          )}
          {job && job.status === "failed" && (
            <div className="mt-4 w-full rounded border border-red-500/40 bg-red-500/10 p-3 text-left text-xs text-red-300">
              {job.error || job.message}
            </div>
          )}
        </div>
      ) : (
        /* Populated Telemetry Panels */
        <div className="flex-1 space-y-3 overflow-y-auto px-3.5 py-3">
          {/* Arc Power & Energy Gauge (matching reference center-right dial) */}
          <div className="rounded border border-[#283142] bg-[#151a24] p-3">
            <div className="relative mx-auto flex h-32 w-48 flex-col items-center justify-end">
              <svg viewBox="0 0 160 95" className="h-28 w-44 overflow-visible">
                <defs>
                  <linearGradient id="powerGaugeGrad" x1="0" y1="0" x2="1" y2="0">
                    <stop offset="0%" stopColor="#14b8a6" />
                    <stop offset="55%" stopColor="#f59e0b" />
                    <stop offset="100%" stopColor="#ef4444" />
                  </linearGradient>
                </defs>
                {/* Background track */}
                <path
                  d="M 18 82 A 62 62 0 0 1 142 82"
                  fill="none"
                  stroke="#273042"
                  strokeWidth="10"
                  strokeLinecap="round"
                />
                {/* Active power arc */}
                <path
                  d="M 18 82 A 62 62 0 0 1 142 82"
                  fill="none"
                  stroke="url(#powerGaugeGrad)"
                  strokeWidth="10"
                  strokeLinecap="round"
                  strokeDasharray={arcLen}
                  strokeDashoffset={dashOffset}
                />
              </svg>
              <div className="absolute bottom-1 flex flex-col items-center">
                <Zap className="mb-0.5 h-3.5 w-3.5 text-amber-400" />
                <div className="font-mono text-lg font-bold leading-none text-white">
                  {avgPowerW >= 1000
                    ? `${(avgPowerW / 1000).toFixed(2)} kW`
                    : `${avgPowerW.toFixed(1)} W`}
                </div>
                <div className="mt-0.5 text-[10px] text-slate-400">
                  Avg IT Power · {s.total_energy_kwh.toFixed(3)} kWh
                </div>
              </div>
            </div>

            {/* Segmented Thermal Margin Bar */}
            <div className="mt-2 border-t border-[#232b3a] pt-2">
              <div className="flex items-center justify-between text-[9px] uppercase tracking-wider text-slate-400">
                <span>Thermal Margin</span>
                <span className="font-mono text-slate-300">
                  Peak {s.peak_temperature_c.toFixed(1)}°C / {result.config.hotspot_threshold}°C
                </span>
              </div>
              <div className="mt-1 grid grid-cols-10 gap-0.5">
                {Array.from({ length: 10 }).map((_, idx) => {
                  const pct =
                    s.peak_temperature_c / Math.max(1, result.config.hotspot_threshold);
                  const active = idx < Math.round(pct * 10);
                  const segColor =
                    idx < 5
                      ? "bg-emerald-500"
                      : idx < 8
                      ? "bg-amber-400"
                      : "bg-red-500";
                  return (
                    <span
                      key={idx}
                      className={`h-1.5 rounded-[1px] ${
                        active ? segColor : "bg-[#262e3f]"
                      }`}
                    />
                  );
                })}
              </div>
            </div>
          </div>

          {/* Toggle KPI View vs Rack Breakdown */}
          <div className="grid grid-cols-2 gap-1 rounded bg-[#141923] p-1 text-[10px] font-semibold">
            <button
              type="button"
              onClick={() => setTab("all")}
              className={`rounded py-1 ${
                tab === "all" ? "bg-[#263042] text-cyan-300" : "text-slate-400"
              }`}
            >
              KPI Summary
            </button>
            <button
              type="button"
              onClick={() => setTab("racks")}
              className={`rounded py-1 ${
                tab === "racks" ? "bg-[#263042] text-amber-300" : "text-slate-400"
              }`}
            >
              Rack Breakdown ({result.racks.length})
            </button>
          </div>

          {tab === "all" ? (
            <>
              {/* D. Simulation Status */}
              <div className="rounded border border-[#283142] bg-[#151a24] px-3 py-2">
                <div className="mb-1 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-300">
                  <Activity className="h-3 w-3 text-cyan-400" /> Simulation Status
                </div>
                <KpiRow
                  label="VMs Processed"
                  value={`${s.total_arrived_vms}`}
                  valueColor="text-slate-200"
                />
                <KpiRow
                  label="Placed / Rejected"
                  value={`${s.total_placed_vms} / ${s.total_rejected_vms}`}
                  ratio={s.acceptance_rate}
                  tone="green"
                  valueColor="text-emerald-300"
                />
                <KpiRow
                  label="Execution Time"
                  value={`${s.execution_time_s.toFixed(2)} s`}
                  valueColor="text-cyan-300"
                />
                {s.cumulative_reward !== null && (
                  <KpiRow
                    label="Eval Cumulative Reward"
                    value={s.cumulative_reward.toFixed(2)}
                    valueColor="text-amber-300"
                  />
                )}
              </div>

              {/* A. Resource Monitoring */}
              <div className="rounded border border-[#283142] bg-[#151a24] px-3 py-2">
                <div className="mb-1 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
                  <Cpu className="h-3 w-3" /> Resource Monitoring
                </div>
                <KpiRow
                  label="CPU Util (Reserved)"
                  value={`${(s.average_cpu_utilization * 100).toFixed(1)}%`}
                  ratio={s.average_cpu_utilization}
                  tone="cyan"
                />
                <KpiRow
                  label="CPU Util (Actual Trace)"
                  value={`${(s.average_actual_cpu_utilization * 100).toFixed(2)}%`}
                  ratio={s.average_actual_cpu_utilization}
                  tone="cyan"
                />
                <KpiRow
                  label="RAM Utilisation"
                  value={`${(s.average_ram_utilization * 100).toFixed(1)}%`}
                  ratio={s.average_ram_utilization}
                  tone="cyan"
                />
                <KpiRow
                  label="Disk I/O Utilisation"
                  value={`${(s.average_disk_io_utilization * 100).toFixed(2)}%`}
                  ratio={s.average_disk_io_utilization}
                  tone="cyan"
                />
                <KpiRow
                  label="VM Acceptance Rate"
                  value={`${(s.acceptance_rate * 100).toFixed(1)}%`}
                  ratio={s.acceptance_rate}
                  tone="green"
                  valueColor="text-emerald-300"
                />
                <KpiRow
                  label="Rejected (Frag / Exh)"
                  value={`${s.total_rejected_vms} (${s.fragmentation_rejections}/${s.aggregate_exhaustion_rejections})`}
                  ratio={s.rejection_rate}
                  tone="red"
                  valueColor={s.total_rejected_vms > 0 ? "text-red-400" : "text-slate-300"}
                />
              </div>

              {/* B. Thermal Monitoring */}
              <div className="rounded border border-[#283142] bg-[#151a24] px-3 py-2">
                <div className="mb-1 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-orange-300">
                  <Flame className="h-3 w-3" /> Thermal Monitoring
                </div>
                <KpiRow
                  label="Average Temperature"
                  value={`${s.average_temperature_c.toFixed(2)} °C`}
                  ratio={(s.average_temperature_c - result.config.ambient_temp) / 50}
                  tone="amber"
                  valueColor="text-cyan-300"
                />
                <KpiRow
                  label="Maximum Temp (T_max)"
                  value={`${s.peak_temperature_c.toFixed(2)} °C`}
                  ratio={(s.peak_temperature_c - result.config.ambient_temp) / 55}
                  tone={s.cumulative_hotspot_events > 0 ? "red" : "amber"}
                  valueColor={
                    s.peak_temperature_c >= result.config.hotspot_threshold
                      ? "text-red-400"
                      : "text-orange-300"
                  }
                />
                <KpiRow
                  label="Thermal Imbalance (std)"
                  value={`${s.average_thermal_imbalance_std.toFixed(3)} °C`}
                  ratio={Math.min(1, s.average_thermal_imbalance_std / 8)}
                  tone="amber"
                />
                <KpiRow
                  label="Hotspot Violations"
                  value={`${s.cumulative_hotspot_events}`}
                  ratio={Math.min(1, s.cumulative_hotspot_events / 10)}
                  tone="red"
                  valueColor={
                    s.cumulative_hotspot_events > 0 ? "text-red-400" : "text-emerald-400"
                  }
                />
              </div>

              {/* C. Energy Monitoring */}
              <div className="rounded border border-[#283142] bg-[#151a24] px-3 py-2">
                <div className="mb-1 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-amber-300">
                  <Zap className="h-3 w-3" /> Energy Monitoring
                </div>
                <KpiRow
                  label={`Total Energy (${s.step_interval_minutes}m step)`}
                  value={`${s.total_energy_kwh.toFixed(4)} kWh`}
                  valueColor="text-amber-300"
                />
                <KpiRow
                  label="Average IT Power"
                  value={`${s.average_total_power_w.toFixed(1)} W`}
                  ratio={gaugeRatio}
                  tone="amber"
                />
                <KpiRow
                  label="Peak IT Power"
                  value={`${s.peak_total_power_w.toFixed(1)} W`}
                  ratio={Math.min(1, s.peak_total_power_w / Math.max(1, maxPossiblePowerW))}
                  tone="amber"
                />
                <div className="mt-1.5 flex items-start gap-1.5 rounded bg-[#11151d] p-1.5 text-[10px] text-slate-500">
                  <Info className="mt-0.5 h-3 w-3 flex-shrink-0 text-slate-500" />
                  <span>{s.pue_note}</span>
                </div>
              </div>
            </>
          ) : (
            /* Rack-by-Rack Power & Thermal Table */
            <div className="space-y-1.5">
              {result.racks.map((r) => (
                <div
                  key={r.rack_id}
                  className="rounded border border-[#283142] bg-[#151a24] p-2.5 text-[11px]"
                >
                  <div className="flex items-center justify-between font-mono">
                    <span className="font-bold text-cyan-300">Rack {r.rack_id}</span>
                    <span className="text-amber-300">{r.total_power_w.toFixed(1)} W</span>
                  </div>
                  <div className="mt-1 grid grid-cols-3 gap-1 font-mono text-[10px] text-slate-400">
                    <span>MaxT: {r.max_temperature_c.toFixed(1)}°C</span>
                    <span>CPU: {(r.cpu_utilization * 100).toFixed(0)}%</span>
                    <span>VMs: {r.active_vm_count}</span>
                  </div>
                  <div className="mt-1 font-mono text-[10px] text-slate-500">
                    Energy: {r.total_energy_kwh.toFixed(4)} kWh
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </aside>
  );
};
