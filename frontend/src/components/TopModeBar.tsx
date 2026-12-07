import React from "react";
import { SlidersHorizontal, Thermometer, Zap } from "lucide-react";
import type { VisualizationOptions } from "../types";

interface TopModeBarProps {
  options: VisualizationOptions;
  onChange: (next: VisualizationOptions) => void;
}

export const TopModeBar: React.FC<TopModeBarProps> = ({ options, onChange }) => {
  const thermalOn = options.viewMode === "thermal";
  const powerOn = options.viewMode === "power";
  const optsOn = options.showOptionsPanel;

  return (
    <div className="border-b border-[#2c3547] bg-[#191f2b]">
      {/* Reference-inspired 3 circular control buttons */}
      <div className="flex items-center justify-center gap-12 py-3 px-4">
        <button
          type="button"
          onClick={() => onChange({ ...options, viewMode: "thermal" })}
          className="group flex flex-col items-center gap-1.5 focus:outline-none"
        >
          <span className="text-[11px] font-medium tracking-wide text-slate-300 group-hover:text-white">
            Thermal View
          </span>
          <div
            className={`flex h-11 w-11 items-center justify-center rounded-full border transition-all duration-200 ${
              thermalOn
                ? "border-orange-400/70 bg-gradient-to-b from-orange-500 to-orange-600 text-white shadow-[0_0_18px_rgba(249,115,22,0.5)]"
                : "border-[#384358] bg-[#242c3b] text-slate-400 hover:border-slate-500 hover:text-slate-200"
            }`}
          >
            <Thermometer className="h-5 w-5" />
          </div>
          <span
            className={`flex items-center gap-1 text-[10px] font-semibold tracking-wider ${
              thermalOn ? "text-orange-400" : "text-slate-500"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                thermalOn ? "bg-orange-400" : "bg-slate-600"
              }`}
            />
            {thermalOn ? "ON" : "OFF"}
          </span>
        </button>

        <button
          type="button"
          onClick={() => onChange({ ...options, viewMode: "power" })}
          className="group flex flex-col items-center gap-1.5 focus:outline-none"
        >
          <span className="text-[11px] font-medium tracking-wide text-slate-300 group-hover:text-white">
            Power View
          </span>
          <div
            className={`flex h-11 w-11 items-center justify-center rounded-full border transition-all duration-200 ${
              powerOn
                ? "border-amber-400/70 bg-gradient-to-b from-amber-500 to-orange-600 text-white shadow-[0_0_18px_rgba(245,158,11,0.45)]"
                : "border-[#384358] bg-[#242c3b] text-slate-400 hover:border-slate-500 hover:text-slate-200"
            }`}
          >
            <Zap className="h-5 w-5" />
          </div>
          <span
            className={`flex items-center gap-1 text-[10px] font-semibold tracking-wider ${
              powerOn ? "text-amber-400" : "text-slate-500"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                powerOn ? "bg-amber-400" : "bg-slate-600"
              }`}
            />
            {powerOn ? "ON" : "OFF"}
          </span>
        </button>

        <button
          type="button"
          onClick={() => onChange({ ...options, showOptionsPanel: !options.showOptionsPanel })}
          className="group flex flex-col items-center gap-1.5 focus:outline-none"
        >
          <span className="text-[11px] font-medium tracking-wide text-slate-300 group-hover:text-white">
            Options
          </span>
          <div
            className={`flex h-11 w-11 items-center justify-center rounded-full border transition-all duration-200 ${
              optsOn
                ? "border-cyan-400/70 bg-gradient-to-b from-cyan-500 to-teal-600 text-white shadow-[0_0_16px_rgba(34,211,238,0.4)]"
                : "border-[#384358] bg-[#242c3b] text-slate-400 hover:border-slate-500 hover:text-slate-200"
            }`}
          >
            <SlidersHorizontal className="h-5 w-5" />
          </div>
          <span
            className={`flex items-center gap-1 text-[10px] font-semibold tracking-wider ${
              optsOn ? "text-cyan-400" : "text-slate-500"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                optsOn ? "bg-cyan-400" : "bg-slate-600"
              }`}
            />
            {optsOn ? "ON" : "OFF"}
          </span>
        </button>
      </div>

      {/* Interactive Options Drawer */}
      {options.showOptionsPanel && (
        <div className="border-t border-[#2c3547] bg-[#151a24] px-4 py-2.5">
          <div className="mx-auto grid max-w-4xl grid-cols-2 gap-3 text-xs sm:grid-cols-3 lg:grid-cols-6">
            <label className="flex flex-col gap-1">
              <span className="text-[10px] uppercase tracking-wider text-slate-400">
                Temp Min (°C)
              </span>
              <input
                type="number"
                value={options.tempMinC}
                onChange={(e) =>
                  onChange({ ...options, tempMinC: Number(e.target.value) || 20 })
                }
                className="rounded border border-[#2c3547] bg-[#1c222e] px-2 py-1 font-mono text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[10px] uppercase tracking-wider text-slate-400">
                Temp Max (°C)
              </span>
              <input
                type="number"
                value={options.tempMaxC}
                onChange={(e) =>
                  onChange({ ...options, tempMaxC: Number(e.target.value) || 85 })
                }
                className="rounded border border-[#2c3547] bg-[#1c222e] px-2 py-1 font-mono text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[10px] uppercase tracking-wider text-slate-400">
                Power Min (W)
              </span>
              <input
                type="number"
                value={options.powerMinW}
                onChange={(e) =>
                  onChange({ ...options, powerMinW: Number(e.target.value) || 100 })
                }
                className="rounded border border-[#2c3547] bg-[#1c222e] px-2 py-1 font-mono text-xs text-slate-200 focus:border-amber-500 focus:outline-none"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[10px] uppercase tracking-wider text-slate-400">
                Power Max (W)
              </span>
              <input
                type="number"
                value={options.powerMaxW}
                onChange={(e) =>
                  onChange({ ...options, powerMaxW: Number(e.target.value) || 350 })
                }
                className="rounded border border-[#2c3547] bg-[#1c222e] px-2 py-1 font-mono text-xs text-slate-200 focus:border-amber-500 focus:outline-none"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[10px] uppercase tracking-wider text-slate-400">
                Heat Blend ({Math.round(options.blendIntensity * 100)}%)
              </span>
              <input
                type="range"
                min={0.35}
                max={1.0}
                step={0.05}
                value={options.blendIntensity}
                onChange={(e) =>
                  onChange({ ...options, blendIntensity: Number(e.target.value) })
                }
                className="dc-slider mt-2 w-full accent-cyan-400"
              />
            </label>
            <div className="flex flex-col justify-center gap-1.5">
              <label className="flex cursor-pointer items-center gap-2 text-[11px] text-slate-300">
                <input
                  type="checkbox"
                  checked={options.showHostLabels}
                  onChange={(e) =>
                    onChange({ ...options, showHostLabels: e.target.checked })
                  }
                  className="rounded border-slate-600 bg-slate-800 text-cyan-500"
                />
                Host IDs
              </label>
              <label className="flex cursor-pointer items-center gap-2 text-[11px] text-slate-300">
                <input
                  type="checkbox"
                  checked={options.pseudo3D}
                  onChange={(e) =>
                    onChange({ ...options, pseudo3D: e.target.checked })
                  }
                  className="rounded border-slate-600 bg-slate-800 text-cyan-500"
                />
                2.5D Room Tilt
              </label>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
