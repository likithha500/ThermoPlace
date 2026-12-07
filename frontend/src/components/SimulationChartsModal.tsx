import React from "react";
import { X } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { SimulationResult } from "../types";

interface SimulationChartsModalProps {
  result: SimulationResult;
  onClose: () => void;
}

export const SimulationChartsModal: React.FC<SimulationChartsModalProps> = ({
  result,
  onClose,
}) => {
  const ts = result.timeseries;
  const hasTraining = result.training_history && result.training_history.length > 0;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
      <div className="flex max-h-[90vh] w-full max-w-5xl flex-col rounded border border-[#323d52] bg-[#161b24] shadow-2xl">
        <div className="flex items-center justify-between border-b border-[#2c3547] px-5 py-3">
          <div>
            <h2 className="text-sm font-bold text-white">
              Time-Series Telemetry — {result.name}
            </h2>
            <p className="font-mono text-[11px] text-slate-400">
              {result.exp_id} · {result.summary.algorithm} · {ts.length} discrete steps
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 text-slate-400 hover:bg-[#232b3b] hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="grid flex-1 grid-cols-1 gap-4 overflow-y-auto p-5 md:grid-cols-2">
          {/* Temperature Dynamics */}
          <div className="rounded border border-[#2a3344] bg-[#1b212d] p-3">
            <h3 className="mb-2 text-xs font-semibold text-orange-300">
              Simulated Host Temperatures (°C)
            </h3>
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={ts}>
                  <CartesianGrid stroke="#273042" strokeDasharray="3 3" />
                  <XAxis dataKey="time_step" stroke="#64748b" fontSize={10} />
                  <YAxis stroke="#64748b" fontSize={10} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#141923",
                      border: "1px solid #334155",
                      fontSize: "11px",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <Line type="monotone" dataKey="max_temp_c" name="Max Temp" stroke="#ef4444" dot={false} strokeWidth={2} />
                  <Line type="monotone" dataKey="mean_temp_c" name="Avg Temp" stroke="#f59e0b" dot={false} strokeWidth={1.6} />
                  <Line type="monotone" dataKey="min_temp_c" name="Min Temp" stroke="#38bdf8" dot={false} strokeWidth={1.4} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Power & Thermal Imbalance */}
          <div className="rounded border border-[#2a3344] bg-[#1b212d] p-3">
            <h3 className="mb-2 text-xs font-semibold text-amber-300">
              Total IT Power (W) & Thermal Imbalance (std °C)
            </h3>
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={ts}>
                  <CartesianGrid stroke="#273042" strokeDasharray="3 3" />
                  <XAxis dataKey="time_step" stroke="#64748b" fontSize={10} />
                  <YAxis yAxisId="left" stroke="#f59e0b" fontSize={10} />
                  <YAxis yAxisId="right" orientation="right" stroke="#22d3ee" fontSize={10} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#141923",
                      border: "1px solid #334155",
                      fontSize: "11px",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <Line yAxisId="left" type="monotone" dataKey="total_power_w" name="Power (W)" stroke="#f59e0b" dot={false} strokeWidth={2} />
                  <Line yAxisId="right" type="monotone" dataKey="thermal_imbalance_std" name="Imbalance (std °C)" stroke="#22d3ee" dot={false} strokeWidth={1.8} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Resource Utilization */}
          <div className="rounded border border-[#2a3344] bg-[#1b212d] p-3">
            <h3 className="mb-2 text-xs font-semibold text-cyan-300">
              Mean Host Resource Utilization Ratio
            </h3>
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={ts}>
                  <CartesianGrid stroke="#273042" strokeDasharray="3 3" />
                  <XAxis dataKey="time_step" stroke="#64748b" fontSize={10} />
                  <YAxis domain={[0, 1]} stroke="#64748b" fontSize={10} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#141923",
                      border: "1px solid #334155",
                      fontSize: "11px",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <Line type="monotone" dataKey="mean_cpu_util" name="Reserved CPU" stroke="#22d3ee" dot={false} strokeWidth={1.8} />
                  <Line type="monotone" dataKey="mean_ram_util" name="RAM" stroke="#14b8a6" dot={false} strokeWidth={1.8} />
                  <Line type="monotone" dataKey="mean_disk_io_util" name="Disk I/O" stroke="#a855f7" dot={false} strokeWidth={1.6} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Training Progression (strictly separated if Train + Eval was executed) */}
          {hasTraining ? (
            <div className="rounded border border-[#2a3344] bg-[#1b212d] p-3">
              <h3 className="mb-2 text-xs font-semibold text-emerald-300">
                Training Episode Progression (Separate from Greedy Eval)
              </h3>
              <div className="h-52">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={result.training_history}>
                    <CartesianGrid stroke="#273042" strokeDasharray="3 3" />
                    <XAxis dataKey="episode" stroke="#64748b" fontSize={10} />
                    <YAxis yAxisId="left" stroke="#22c55e" fontSize={10} />
                    <YAxis yAxisId="right" orientation="right" stroke="#f59e0b" fontSize={10} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#141923",
                        border: "1px solid #334155",
                        fontSize: "11px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Line yAxisId="left" type="monotone" dataKey="cumulative_reward" name="Train Reward" stroke="#22c55e" strokeWidth={2} />
                    <Line yAxisId="right" type="monotone" dataKey="epsilon" name="Epsilon" stroke="#f59e0b" strokeWidth={1.6} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          ) : (
            <div className="rounded border border-[#2a3344] bg-[#1b212d] p-3">
              <h3 className="mb-2 text-xs font-semibold text-slate-300">
                Active VMs & Rejections per Step
              </h3>
              <div className="h-52">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={ts}>
                    <CartesianGrid stroke="#273042" strokeDasharray="3 3" />
                    <XAxis dataKey="time_step" stroke="#64748b" fontSize={10} />
                    <YAxis stroke="#64748b" fontSize={10} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#141923",
                        border: "1px solid #334155",
                        fontSize: "11px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Line type="monotone" dataKey="active_vms" name="Active VMs" stroke="#22c55e" dot={false} strokeWidth={1.8} />
                    <Line type="monotone" dataKey="vms_rejected" name="Rejected VMs" stroke="#ef4444" dot={false} strokeWidth={1.8} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
