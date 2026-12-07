import React, { useEffect, useState } from "react";
import { GitCompare, Play, RefreshCw } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import type { CheckpointInfo, HistoryItem, SimulationConfig, SimulationResult } from "../types";

interface ComparisonPageProps {
  baseConfig: SimulationConfig;
  checkpoints: CheckpointInfo[];
  preselectedIds: string[];
  onRefreshHistory: () => void;
}

export const ComparisonPage: React.FC<ComparisonPageProps> = ({
  baseConfig,
  checkpoints,
  preselectedIds,
  onRefreshHistory,
}) => {
  const [runs, setRuns] = useState<SimulationResult[]>([]);
  const [phase5, setPhase5] = useState<Record<string, any> | null>(null);
  const [historyItems, setHistoryItems] = useState<HistoryItem[]>([]);
  const [selectedExpIds, setSelectedExpIds] = useState<string[]>(preselectedIds);
  const [checkpointId, setCheckpointId] = useState<string>("");
  const [qTrainEps, setQTrainEps] = useState<number>(3);
  const [jobId, setJobId] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<string | null>(null);
  const [jobMsg, setJobMsg] = useState<string>("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadData = async () => {
    try {
      const [hRes, p5Res] = await Promise.all([
        api.getHistory(),
        api.getPhase5Summary(),
      ]);
      setHistoryItems(hRes.experiments || []);
      setPhase5(p5Res);
    } catch (err: any) {
      setErrorMsg(err.message);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  // Load any preselected experiment details
  useEffect(() => {
    if (preselectedIds.length === 0) return;
    setSelectedExpIds(preselectedIds);
    Promise.all(
      preselectedIds.map((id) => api.getHistoryDetail(id).catch(() => null))
    ).then((loaded) => {
      setRuns(loaded.filter(Boolean) as SimulationResult[]);
    });
  }, [preselectedIds.join(",")]);

  // Poll running 3-way comparison
  useEffect(() => {
    if (!jobId || (jobStatus !== "queued" && jobStatus !== "running")) return;
    const timer = window.setInterval(async () => {
      try {
        const res = await api.getComparisonStatus(jobId);
        setJobStatus(res.status);
        setJobMsg(res.message);
        if (res.status === "completed" && res.result?.runs) {
          setRuns(res.result.runs);
          loadData();
          onRefreshHistory();
        } else if (res.status === "failed") {
          setErrorMsg(res.error || res.message);
        }
      } catch (err: any) {
        setErrorMsg(err.message);
      }
    }, 900);
    return () => window.clearInterval(timer);
  }, [jobId, jobStatus]);

  const compatibleCheckpoints = checkpoints.filter(
    (c) => c.compatible_v2 && c.feature_set === baseConfig.feature_set
  );

  const handleRunThreeWay = async () => {
    setErrorMsg(null);
    try {
      const res = await api.startComparison(baseConfig, checkpointId || null, qTrainEps);
      setJobId(res.job_id);
      setJobStatus(res.status);
      setJobMsg(res.message);
    } catch (err: any) {
      setErrorMsg(err.message);
    }
  };

  const handleLoadSelected = async (id: string) => {
    const next = selectedExpIds.includes(id)
      ? selectedExpIds.filter((x) => x !== id)
      : [...selectedExpIds, id].slice(-5);
    setSelectedExpIds(next);
    const loaded = await Promise.all(
      next.map((eid) => api.getHistoryDetail(eid).catch(() => null))
    );
    setRuns(loaded.filter(Boolean) as SimulationResult[]);
  };

  const barData = runs.map((r) => ({
    name: `${r.summary.algorithm} (${r.exp_id.slice(-4)})`,
    cpu_pct: Number((r.summary.average_cpu_utilization * 100).toFixed(2)),
    ram_pct: Number((r.summary.average_ram_utilization * 100).toFixed(2)),
    disk_pct: Number((r.summary.average_disk_io_utilization * 100).toFixed(2)),
    acceptance_pct: Number((r.summary.acceptance_rate * 100).toFixed(2)),
    peak_temp_c: Number(r.summary.peak_temperature_c.toFixed(2)),
    avg_temp_c: Number(r.summary.average_temperature_c.toFixed(2)),
    imbalance_c: Number(r.summary.average_thermal_imbalance_std.toFixed(3)),
    energy_kwh: Number(r.summary.total_energy_kwh.toFixed(4)),
  }));

  // Combined time-series for peak temperature trajectory comparison
  const stepSeries = (() => {
    if (runs.length === 0) return [];
    const maxLen = Math.max(...runs.map((r) => r.timeseries.length));
    const rows: Record<string, any>[] = [];
    for (let i = 0; i < maxLen; i++) {
      const pt: Record<string, any> = { time_step: i };
      runs.forEach((r, idx) => {
        if (r.timeseries[i]) {
          pt[`temp_${idx}`] = r.timeseries[i].max_temp_c;
          pt[`power_${idx}`] = r.timeseries[i].total_power_w;
        }
      });
      rows.push(pt);
    }
    return rows;
  })();

  const lineColors = ["#38bdf8", "#f59e0b", "#22c55e", "#f43f5e", "#a855f7"];

  return (
    <div className="flex-1 space-y-5 overflow-y-auto bg-[#161b24] p-5">
      {/* Header & 3-Way Synchronized Benchmark Launcher */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded border border-[#2c3547] bg-[#1a202c] p-4">
        <div className="flex items-center gap-3">
          <GitCompare className="h-5 w-5 text-cyan-400" />
          <div>
            <h1 className="text-sm font-bold text-white">
              Algorithm Comparison — First Fit vs Random Feasible vs Q-Learning
            </h1>
            <p className="text-[11px] text-slate-400">
              Benchmarks identical Bitbrains workloads, topologies, thermal settings, and seeds. Strictly separates training vs greedy evaluation and historical Phase 5 vs live runs.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <select
            value={checkpointId}
            onChange={(e) => setCheckpointId(e.target.value)}
            className="rounded border border-[#2f394b] bg-[#141923] px-2.5 py-1.5 text-xs text-slate-200"
          >
            <option value="">Q-Learn: Quick Train ({qTrainEps} eps) + Greedy Eval</option>
            {compatibleCheckpoints.map((c) => (
              <option key={c.id} value={c.id}>
                Eval Checkpoint: {c.id} ({c.num_entries} states)
              </option>
            ))}
          </select>

          {!checkpointId && (
            <input
              type="number"
              min={1}
              max={25}
              value={qTrainEps}
              onChange={(e) => setQTrainEps(Math.max(1, Number(e.target.value) || 3))}
              title="Quick training episodes when no checkpoint selected"
              className="w-16 rounded border border-[#2f394b] bg-[#141923] px-2 py-1.5 font-mono text-xs text-slate-200"
            />
          )}

          <button
            type="button"
            disabled={jobStatus === "queued" || jobStatus === "running"}
            onClick={handleRunThreeWay}
            className="flex items-center gap-2 rounded bg-gradient-to-r from-cyan-600 to-teal-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:from-cyan-500 hover:to-teal-500 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5 fill-current" />
            Run 3-Way Comparison
          </button>
        </div>
      </div>

      {jobStatus && (jobStatus === "queued" || jobStatus === "running") && (
        <div className="flex items-center gap-2 rounded border border-cyan-500/40 bg-cyan-500/10 px-4 py-2.5 font-mono text-xs text-cyan-300">
          <RefreshCw className="h-4 w-4 animate-spin" />
          <span>{jobMsg}</span>
        </div>
      )}

      {errorMsg && (
        <div className="rounded border border-red-500/40 bg-red-500/10 px-4 py-2.5 text-xs text-red-300">
          {errorMsg}
        </div>
      )}

      {/* Select from previously executed dashboard runs */}
      {historyItems.filter((h) => h.reopenable).length > 0 && (
        <div className="rounded border border-[#2c3547] bg-[#1a202c] p-3">
          <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Select Executed Dashboard Runs to Compare ({runs.length} active)
          </div>
          <div className="flex flex-wrap gap-1.5">
            {historyItems
              .filter((h) => h.reopenable)
              .slice(0, 12)
              .map((h) => {
                const active = runs.some((r) => r.exp_id === h.id);
                return (
                  <button
                    key={h.id}
                    type="button"
                    onClick={() => handleLoadSelected(h.id)}
                    className={`rounded border px-2.5 py-1 font-mono text-[10px] transition ${
                      active
                        ? "border-cyan-400 bg-cyan-500/20 text-cyan-200"
                        : "border-[#2e384b] bg-[#141923] text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {h.name} · {h.max_vms}VM · seed {h.seed}
                  </button>
                );
              })}
          </div>
        </div>
      )}

      {/* Live Evaluation Comparison Metrics Table */}
      {runs.length > 0 ? (
        <>
          <div className="rounded border border-[#2c3547] bg-[#1a202c]">
            <div className="flex items-center justify-between border-b border-[#2c3547] px-4 py-2.5">
              <span className="text-xs font-semibold text-white">
                Evaluation Runs Comparison Matrix (Greedy Evaluation Mode)
              </span>
              <span className="rounded bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
                Live Dashboard Runs · Eval Only
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-[11px]">
                <thead className="border-b border-[#2a3344] bg-[#141923] text-[10px] text-slate-400">
                  <tr>
                    <th className="px-3 py-2">Algorithm / ID</th>
                    <th className="px-3 py-2">Accept %</th>
                    <th className="px-3 py-2">Reject %</th>
                    <th className="px-3 py-2">CPU %</th>
                    <th className="px-3 py-2">RAM %</th>
                    <th className="px-3 py-2">Disk %</th>
                    <th className="px-3 py-2">Avg T</th>
                    <th className="px-3 py-2">Peak T</th>
                    <th className="px-3 py-2">Imbal</th>
                    <th className="px-3 py-2">Hotspots</th>
                    <th className="px-3 py-2">Energy (kWh)</th>
                    <th className="px-3 py-2">Frag %</th>
                    <th className="px-3 py-2">Exec (s)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#252d3e]">
                  {runs.map((r) => (
                    <tr key={r.exp_id} className="hover:bg-[#222938]">
                      <td className="px-3 py-2 font-semibold text-cyan-300">
                        {r.summary.algorithm}
                        <div className="text-[9px] font-normal text-slate-500">
                          {r.exp_id} · {r.config.feature_set}
                        </div>
                      </td>
                      <td className="px-3 py-2 text-emerald-300">
                        {(r.summary.acceptance_rate * 100).toFixed(2)}%
                      </td>
                      <td className="px-3 py-2 text-red-400">
                        {(r.summary.rejection_rate * 100).toFixed(2)}%
                      </td>
                      <td className="px-3 py-2">{(r.summary.average_cpu_utilization * 100).toFixed(1)}%</td>
                      <td className="px-3 py-2">{(r.summary.average_ram_utilization * 100).toFixed(1)}%</td>
                      <td className="px-3 py-2">{(r.summary.average_disk_io_utilization * 100).toFixed(2)}%</td>
                      <td className="px-3 py-2">{r.summary.average_temperature_c.toFixed(2)}°C</td>
                      <td className="px-3 py-2 text-orange-300">{r.summary.peak_temperature_c.toFixed(2)}°C</td>
                      <td className="px-3 py-2 text-cyan-200">{r.summary.average_thermal_imbalance_std.toFixed(3)}°C</td>
                      <td className="px-3 py-2">{r.summary.cumulative_hotspot_events}</td>
                      <td className="px-3 py-2 text-amber-300">{r.summary.total_energy_kwh.toFixed(4)}</td>
                      <td className="px-3 py-2">{r.summary.fragmentation_rejection_percentage.toFixed(1)}%</td>
                      <td className="px-3 py-2 text-slate-400">{r.summary.execution_time_s.toFixed(2)}s</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Grouped Bar & Line Charts */}
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <div className="rounded border border-[#2c3547] bg-[#1a202c] p-4">
              <h3 className="mb-2 text-xs font-semibold text-cyan-300">
                Resource Utilization & Acceptance Rate (%)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={barData}>
                    <CartesianGrid stroke="#273042" strokeDasharray="3 3" />
                    <XAxis dataKey="name" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={10} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#141923",
                        border: "1px solid #334155",
                        fontSize: "11px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Bar dataKey="acceptance_pct" name="Acceptance %" fill="#22c55e" />
                    <Bar dataKey="cpu_pct" name="CPU Util %" fill="#22d3ee" />
                    <Bar dataKey="ram_pct" name="RAM Util %" fill="#14b8a6" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded border border-[#2c3547] bg-[#1a202c] p-4">
              <h3 className="mb-2 text-xs font-semibold text-orange-300">
                Peak Host Temperature Over Time (°C)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={stepSeries}>
                    <CartesianGrid stroke="#273042" strokeDasharray="3 3" />
                    <XAxis dataKey="time_step" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={10} domain={["auto", "auto"]} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#141923",
                        border: "1px solid #334155",
                        fontSize: "11px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    {runs.map((r, idx) => (
                      <Line
                        key={r.exp_id}
                        type="monotone"
                        dataKey={`temp_${idx}`}
                        name={`${r.summary.algorithm} (${r.exp_id.slice(-4)})`}
                        stroke={lineColors[idx % lineColors.length]}
                        dot={false}
                        strokeWidth={2}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </>
      ) : (
        <div className="rounded border border-dashed border-[#2d3648] bg-[#1a202c]/50 p-6 text-center text-xs text-slate-400">
          Click <span className="font-semibold text-cyan-300">Run 3-Way Comparison</span> above or select existing executed runs to compare First Fit, Random Feasible, and Q-Learning.
        </div>
      )}

      {/* Historical Phase 5 Benchmark Results (strictly labeled and preserved from repo) */}
      {phase5 && phase5.pilot_checkpoint_comparison?.length > 0 && (
        <div className="rounded border border-[#2c3547] bg-[#1a202c] p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-xs font-bold text-amber-300">
                Historical Phase 5 Benchmarks (1,250 Bitbrains VMs · 200 Hosts · 1,000 Steps)
              </h3>
              <p className="text-[11px] text-slate-400">
                Actual persisted greedy evaluation results from results/phase5/ (kept separate from live dashboard runs).
              </p>
            </div>
            <span className="rounded bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] text-amber-300">
              Historical Phase 5 Benchmark
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-[11px]">
              <thead className="border-b border-[#2a3344] bg-[#141923] text-[10px] text-slate-400">
                <tr>
                  <th className="px-3 py-2">Checkpoint Ep</th>
                  <th className="px-3 py-2">Placed</th>
                  <th className="px-3 py-2">Rejected</th>
                  <th className="px-3 py-2">Accept %</th>
                  <th className="px-3 py-2">Peak T (°C)</th>
                  <th className="px-3 py-2">Imbal (°C)</th>
                  <th className="px-3 py-2">Avg Power (W)</th>
                  <th className="px-3 py-2">Frag Rej</th>
                  <th className="px-3 py-2">Q-Table Entries</th>
                  <th className="px-3 py-2">Eval Reward</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#252d3e]">
                {phase5.pilot_checkpoint_comparison.map((row: any, i: number) => (
                  <tr key={i} className="hover:bg-[#222938]">
                    <td className="px-3 py-2 font-bold text-amber-300">
                      Episode {row.checkpoint_episode}
                    </td>
                    <td className="px-3 py-2 text-emerald-300">{row.total_placed_vms}</td>
                    <td className="px-3 py-2 text-red-400">{row.total_rejected_vms}</td>
                    <td className="px-3 py-2">{(Number(row.acceptance_rate) * 100).toFixed(2)}%</td>
                    <td className="px-3 py-2">{Number(row.peak_temperature_c).toFixed(2)}</td>
                    <td className="px-3 py-2">{Number(row.average_thermal_imbalance_std).toFixed(4)}</td>
                    <td className="px-3 py-2">{Number(row.average_total_power_w).toFixed(1)}</td>
                    <td className="px-3 py-2">{row.fragmentation_rejections}</td>
                    <td className="px-3 py-2">{row.q_table_entries}</td>
                    <td className="px-3 py-2">{Number(row.cumulative_reward).toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
