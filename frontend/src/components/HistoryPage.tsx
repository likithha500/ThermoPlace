import React, { useEffect, useState } from "react";
import { ExternalLink, GitCompare, History, RefreshCw } from "lucide-react";
import { api } from "../api";
import type { HistoryItem, SimulationResult } from "../types";

interface HistoryPageProps {
  onReopenExperiment: (result: SimulationResult) => void;
  onCompareSelected: (ids: string[]) => void;
}

export const HistoryPage: React.FC<HistoryPageProps> = ({
  onReopenExperiment,
  onCompareSelected,
}) => {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadHistory = async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await api.getHistory();
      setItems(res.experiments || []);
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadHistory();
  }, []);

  const handleReopen = async (id: string) => {
    try {
      const detail = await api.getHistoryDetail(id);
      onReopenExperiment(detail);
    } catch (err: any) {
      setErrorMsg(err.message);
    }
  };

  const toggleSelect = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id].slice(-5)
    );
  };

  return (
    <div className="flex-1 space-y-4 overflow-y-auto bg-[#161b24] p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded border border-[#2c3547] bg-[#1a202c] p-4">
        <div className="flex items-center gap-2.5">
          <History className="h-5 w-5 text-cyan-400" />
          <div>
            <h1 className="text-sm font-bold text-white">
              Experiment History & Saved Checkpoints
            </h1>
            <p className="text-[11px] text-slate-400">
              Every simulation run is saved in an isolated experiment directory without overwriting previous runs or Phase 5 artifacts.
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {selectedIds.length >= 2 && (
            <button
              type="button"
              onClick={() => onCompareSelected(selectedIds)}
              className="flex items-center gap-1.5 rounded bg-cyan-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500"
            >
              <GitCompare className="h-3.5 w-3.5" />
              Compare Selected ({selectedIds.length})
            </button>
          )}
          <button
            type="button"
            onClick={loadHistory}
            className="flex items-center gap-1.5 rounded border border-[#2f394b] bg-[#141923] px-3 py-1.5 text-xs text-slate-300 hover:text-white"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      {errorMsg && (
        <div className="rounded border border-red-500/40 bg-red-500/10 p-3 text-xs text-red-300">
          {errorMsg}
        </div>
      )}

      {items.length === 0 ? (
        <div className="rounded border border-dashed border-[#2d3648] bg-[#1a202c]/40 p-10 text-center text-xs text-slate-400">
          No recorded experiments found yet. Run a simulation from the Control Room to populate history.
        </div>
      ) : (
        <div className="rounded border border-[#2c3547] bg-[#1a202c]">
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-[11px]">
              <thead className="border-b border-[#2a3344] bg-[#141923] text-[10px] text-slate-400">
                <tr>
                  <th className="px-3 py-2.5">Compare</th>
                  <th className="px-3 py-2.5">Experiment ID</th>
                  <th className="px-3 py-2.5">Date / Time</th>
                  <th className="px-3 py-2.5">Source / Mode</th>
                  <th className="px-3 py-2.5">Algorithm</th>
                  <th className="px-3 py-2.5">Workload</th>
                  <th className="px-3 py-2.5">Accept %</th>
                  <th className="px-3 py-2.5">Peak T</th>
                  <th className="px-3 py-2.5">Imbal</th>
                  <th className="px-3 py-2.5">Energy / Power</th>
                  <th className="px-3 py-2.5">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#252d3e]">
                {items.map((item) => {
                  const s = item.summary || {};
                  const checked = selectedIds.includes(item.id);
                  return (
                    <tr key={item.id} className="hover:bg-[#222938]">
                      <td className="px-3 py-2">
                        {item.reopenable ? (
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggleSelect(item.id)}
                            className="rounded border-slate-600 bg-slate-800 text-cyan-500"
                          />
                        ) : (
                          <span className="text-slate-600">—</span>
                        )}
                      </td>
                      <td className="px-3 py-2">
                        <div className="font-semibold text-cyan-300">{item.id}</div>
                        <div className="text-[10px] text-slate-500">{item.name}</div>
                      </td>
                      <td className="px-3 py-2 text-slate-400">{item.created_at}</td>
                      <td className="px-3 py-2">
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] ${
                            item.source_type === "historical_phase5"
                              ? "bg-amber-500/15 text-amber-300"
                              : "bg-cyan-500/15 text-cyan-300"
                          }`}
                        >
                          {item.source_type}
                        </span>
                      </td>
                      <td className="px-3 py-2 text-slate-200">
                        {item.algorithm} ({item.feature_set})
                        {item.checkpoint_ref && (
                          <div className="max-w-[180px] truncate text-[9px] text-slate-500">
                            ckpt: {item.checkpoint_ref}
                          </div>
                        )}
                      </td>
                      <td className="px-3 py-2 text-slate-300">
                        {item.max_vms} VMs · {item.racks}x{item.hosts_per_rack} · seed {item.seed}
                      </td>
                      <td className="px-3 py-2 text-emerald-300">
                        {s.acceptance_rate !== undefined
                          ? `${(Number(s.acceptance_rate) * 100).toFixed(2)}%`
                          : "—"}
                      </td>
                      <td className="px-3 py-2 text-orange-300">
                        {s.peak_temperature_c !== undefined
                          ? `${Number(s.peak_temperature_c).toFixed(2)}°C`
                          : "—"}
                      </td>
                      <td className="px-3 py-2 text-cyan-200">
                        {s.average_thermal_imbalance_std !== undefined
                          ? `${Number(s.average_thermal_imbalance_std).toFixed(3)}°C`
                          : "—"}
                      </td>
                      <td className="px-3 py-2 text-amber-300">
                        {s.total_energy_kwh !== undefined
                          ? `${Number(s.total_energy_kwh).toFixed(4)} kWh`
                          : s.average_total_power_w !== undefined
                          ? `${Number(s.average_total_power_w).toFixed(1)} W`
                          : "—"}
                      </td>
                      <td className="px-3 py-2">
                        {item.reopenable ? (
                          <button
                            type="button"
                            onClick={() => handleReopen(item.id)}
                            className="inline-flex items-center gap-1 rounded border border-cyan-500/40 bg-cyan-500/10 px-2 py-1 text-[10px] font-semibold text-cyan-300 hover:bg-cyan-500/20"
                          >
                            <ExternalLink className="h-3 w-3" /> Open
                          </button>
                        ) : (
                          <span className="text-[10px] text-slate-500">Benchmark Archive</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
