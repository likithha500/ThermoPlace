import React, { useMemo, useState } from "react";
import {
  Activity,
  Cpu,
  Flame,
  HardDrive,
  Info,
  Layers,
  MemoryStick,
  Pause,
  Play,
  Server,
  X,
  Zap,
} from "lucide-react";
import type {
  HostState,
  RackState,
  SimulationConfig,
  SimulationResult,
  VisualizationOptions,
} from "../types";
import { powerToColor, temperatureBadge, temperatureToColor } from "../utils/colors";

interface DataCenterFloorPlanProps {
  config: SimulationConfig;
  result: SimulationResult | null;
  options: VisualizationOptions;
  isRunning: boolean;
  progress: number;
  statusMessage: string;
}

export const DataCenterFloorPlan: React.FC<DataCenterFloorPlanProps> = ({
  config,
  result,
  options,
  isRunning,
  progress,
  statusMessage,
}) => {
  const [selectedHostId, setSelectedHostId] = useState<string | null>(null);
  const [hoveredHost, setHoveredHost] = useState<{
    host: HostState;
    x: number;
    y: number;
  } | null>(null);
  const [playbackIdx, setPlaybackIdx] = useState<number | null>(null);
  const [isPlayingTimeline, setIsPlayingTimeline] = useState(false);

  const hasFrameTimeline = Boolean(
    result &&
      result.timeseries.length > 0 &&
      result.timeseries[0].host_temperatures
  );

  React.useEffect(() => {
    setPlaybackIdx(null);
    setIsPlayingTimeline(false);
  }, [result?.exp_id]);

  React.useEffect(() => {
    if (!isPlayingTimeline || !result || !hasFrameTimeline) return;
    const timer = window.setInterval(() => {
      setPlaybackIdx((prev) => {
        const cur = prev === null ? 0 : prev;
        if (cur + 1 >= result.timeseries.length) {
          setIsPlayingTimeline(false);
          return result.timeseries.length - 1;
        }
        return cur + 1;
      });
    }, 120);
    return () => window.clearInterval(timer);
  }, [isPlayingTimeline, result, hasFrameTimeline]);

  // Build effective hosts & racks (either from completed simulation or configured blueprint)
  const { racks, hostsByRack, allHosts } = useMemo(() => {
    if (result) {
      const frameTemps =
        playbackIdx !== null && hasFrameTimeline
          ? result.timeseries[playbackIdx]?.host_temperatures
          : undefined;

      const hosts: HostState[] = result.hosts.map((h) => {
        if (!frameTemps || frameTemps[h.host_id] === undefined) return h;
        const t = frameTemps[h.host_id];
        return {
          ...h,
          simulated_temperature_c: t,
          is_hotspot: t >= result.config.hotspot_threshold,
        };
      });

      const byRack = new Map<number, HostState[]>();
      for (const h of hosts) {
        const list = byRack.get(h.rack_id) || [];
        list.push(h);
        byRack.set(h.rack_id, list);
      }
      for (const list of byRack.values()) {
        list.sort((a, b) => a.rack_slot - b.rack_slot);
      }

      const rackList: RackState[] = result.racks.map((r) => {
        const rHosts = byRack.get(r.rack_id) || [];
        if (!frameTemps || rHosts.length === 0) return r;
        const temps = rHosts.map((x) => x.simulated_temperature_c);
        return {
          ...r,
          mean_temperature_c: temps.reduce((a, b) => a + b, 0) / temps.length,
          max_temperature_c: Math.max(...temps),
        };
      });

      return { racks: rackList, hostsByRack: byRack, allHosts: hosts };
    }

    // Standby pre-simulation blueprint derived directly from active config
    const blueprintHosts: HostState[] = [];
    const byRack = new Map<number, HostState[]>();
    const rackList: RackState[] = [];
    for (let r = 0; r < config.racks; r++) {
      const rHosts: HostState[] = [];
      for (let s = 0; s < config.hosts_per_rack; s++) {
        const h: HostState = {
          host_id: `R${r}_H${s}`,
          rack_id: r,
          rack_slot: s,
          total_cpu: config.cpu_per_host,
          used_cpu: 0,
          available_cpu: config.cpu_per_host,
          cpu_utilization: 0,
          actual_cpu_utilization: 0,
          total_ram: config.ram_per_host,
          used_ram: 0,
          available_ram: config.ram_per_host,
          ram_utilization: 0,
          total_disk_io: config.disk_io_per_host,
          used_disk_io: 0,
          used_disk_read: 0,
          used_disk_write: 0,
          available_disk_io: config.disk_io_per_host,
          disk_io_utilization: 0,
          actual_disk_io_utilization: 0,
          simulated_temperature_c: config.ambient_temp,
          inlet_temperature_c: config.ambient_temp,
          is_hotspot: false,
          estimated_power_w: config.idle_power_w,
          energy_kwh: 0,
          idle_power_w: config.idle_power_w,
          max_power_w: config.max_power_w,
          active_vm_count: 0,
          active_vms: [],
        };
        rHosts.push(h);
        blueprintHosts.push(h);
      }
      byRack.set(r, rHosts);
      rackList.push({
        rack_id: r,
        label: `R${r}`,
        host_count: config.hosts_per_rack,
        active_vm_count: 0,
        total_power_w: config.hosts_per_rack * config.idle_power_w,
        total_energy_kwh: 0,
        mean_temperature_c: config.ambient_temp,
        max_temperature_c: config.ambient_temp,
        cpu_utilization: 0,
        ram_utilization: 0,
        disk_io_utilization: 0,
      });
    }
    return { racks: rackList, hostsByRack: byRack, allHosts: blueprintHosts };
  }, [result, config, playbackIdx, hasFrameTimeline]);

  const selectedHost = useMemo(
    () => allHosts.find((h) => h.host_id === selectedHostId) || null,
    [allHosts, selectedHostId]
  );

  const floorStats = useMemo(() => {
    if (allHosts.length === 0) {
      return { minT: 0, avgT: 0, maxT: 0, hotspots: 0, totalPowerW: 0 };
    }
    const temps = allHosts.map((h) => h.simulated_temperature_c);
    const totalPowerW = allHosts.reduce((acc, h) => acc + h.estimated_power_w, 0);
    return {
      minT: Math.min(...temps),
      avgT: temps.reduce((a, b) => a + b, 0) / temps.length,
      maxT: Math.max(...temps),
      hotspots: allHosts.filter((h) => h.is_hotspot).length,
      totalPowerW,
    };
  }, [allHosts]);

  const isCompactTopology = racks.length > 10;
  const activeConfig = result ? result.config : config;

  const getHostColor = (h: HostState) => {
    if (!result) {
      return "rgba(37, 99, 235, 0.22)";
    }
    if (options.viewMode === "thermal") {
      return temperatureToColor(
        h.simulated_temperature_c,
        options.tempMinC,
        options.tempMaxC,
        options.blendIntensity
      );
    }
    return powerToColor(
      h.estimated_power_w,
      options.powerMinW,
      options.powerMaxW,
      options.blendIntensity
    );
  };

  return (
    <div className="relative flex flex-1 flex-col overflow-hidden bg-[#161b24]">
      {/* Floor-plan top telemetry banner */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#252d3d] bg-[#171d28] px-4 py-2 text-xs">
        <div className="flex items-center gap-3">
          <span className="flex items-center gap-1.5 font-semibold text-slate-200">
            <Layers className="h-3.5 w-3.5 text-cyan-400" />
            Data Center Floor Plan
          </span>
          {!result && (
            <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[10px] font-medium text-cyan-300">
              Configured Blueprint ({config.racks} racks × {config.hosts_per_rack} hosts) — Awaiting Run
            </span>
          )}
          {result && (
            <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
              {result.summary.algorithm} · {result.exp_id}
              {playbackIdx !== null ? ` · Step ${playbackIdx}` : " · Final Snapshot"}
            </span>
          )}
        </div>

        <div className="flex items-center gap-4 font-mono text-[11px]">
          {options.viewMode === "thermal" ? (
            <>
              <span className="text-blue-300">
                Min: {floorStats.minT.toFixed(1)}°C
              </span>
              <span className="text-cyan-300">
                Avg: {floorStats.avgT.toFixed(1)}°C
              </span>
              <span className={floorStats.hotspots > 0 ? "font-semibold text-red-400" : "text-amber-300"}>
                Max: {floorStats.maxT.toFixed(1)}°C
              </span>
              <span className={floorStats.hotspots > 0 ? "text-red-400" : "text-emerald-400"}>
                Hotspots: {floorStats.hotspots}
              </span>
            </>
          ) : (
            <>
              <span className="text-teal-300">
                IT Power: {(floorStats.totalPowerW / 1000).toFixed(2)} kW ({floorStats.totalPowerW.toFixed(0)} W)
              </span>
              {result && (
                <span className="text-amber-300">
                  Energy: {result.summary.total_energy_kwh.toFixed(3)} kWh
                </span>
              )}
            </>
          )}
        </div>
      </div>

      {/* Main Architectural Room Canvas */}
      <div className="relative flex-1 overflow-auto p-4 lg:p-6">
        {/* Subtle room floor tile background matching reference image */}
        <div
          className="relative mx-auto flex min-h-full w-full max-w-5xl flex-col justify-between rounded-sm border-2 border-[#3a4356] bg-[#1a202b] p-4 shadow-[inset_0_0_40px_rgba(0,0,0,0.55),0_20px_50px_rgba(0,0,0,0.45)] transition-transform duration-300"
          style={{
            backgroundImage:
              "linear-gradient(to right, rgba(148,163,184,0.06) 1px, transparent 1px), linear-gradient(to bottom, rgba(148,163,184,0.06) 1px, transparent 1px)",
            backgroundSize: "24px 24px",
            transform: options.pseudo3D
              ? "perspective(1200px) rotateX(10deg) scale(0.97)"
              : "none",
          }}
        >
          {/* Running Job Progress Overlay */}
          {isRunning && (
            <div className="absolute inset-0 z-30 flex flex-col items-center justify-center bg-[#0f141d]/80 backdrop-blur-[2px]">
              <div className="w-80 rounded border border-cyan-500/40 bg-[#181f2c] p-4 shadow-2xl">
                <div className="flex items-center justify-between text-xs font-semibold text-cyan-300">
                  <span className="flex items-center gap-2">
                    <Activity className="h-4 w-4 animate-pulse" />
                    Running Simulation
                  </span>
                  <span className="font-mono">{Math.round(progress * 100)}%</span>
                </div>
                <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-[#242c3d]">
                  <div
                    className="h-full bg-gradient-to-r from-cyan-500 to-orange-500 transition-all duration-200"
                    style={{ width: `${Math.max(4, Math.round(progress * 100))}%` }}
                  />
                </div>
                <p className="mt-2 truncate font-mono text-[11px] text-slate-400">
                  {statusMessage}
                </p>
              </div>
            </div>
          )}

          {/* Room Layout: Support Bay (left) + Server Rack Aisles (center) */}
          <div className="flex flex-1 flex-col gap-4 md:flex-row">
            {/* Architectural Facility Support Zone (honest simulator parameters only) */}
            <div className="flex flex-row justify-between gap-2 rounded border border-[#323c4e] bg-[#141923]/90 p-2.5 md:w-36 md:flex-col">
              <div className="space-y-1.5">
                <div className="text-[9px] font-bold uppercase tracking-widest text-slate-500">
                  IT Power Bus
                </div>
                <div className="rounded border border-[#3d3428] bg-[#211d1a] p-2 text-[10px]">
                  <div className="font-mono font-semibold text-amber-300">
                    {floorStats.totalPowerW.toFixed(0)} W
                  </div>
                  <div className="text-[9px] text-slate-400">
                    {activeConfig.idle_power_w}W idle / {activeConfig.max_power_w}W max
                  </div>
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="text-[9px] font-bold uppercase tracking-widest text-slate-500">
                  CRAH Supply Model
                </div>
                <div className="rounded border border-cyan-900/50 bg-[#14202b] p-2 text-[10px]">
                  <div className="font-mono font-semibold text-cyan-300">
                    {activeConfig.ambient_temp.toFixed(1)} °C
                  </div>
                  <div className="text-[9px] text-slate-400">
                    tau={activeConfig.thermal_tau} · Rth={activeConfig.thermal_resistance}
                  </div>
                  <div className="text-[9px] text-slate-500">
                    alpha={activeConfig.recirculation_alpha}
                  </div>
                </div>
              </div>

              <div className="hidden space-y-1 md:block">
                <div className="text-[9px] font-bold uppercase tracking-widest text-slate-500">
                  Thermal Safety
                </div>
                <div className="rounded border border-[#2c3547] bg-[#181f2c] p-2 text-[10px]">
                  <div className="flex justify-between">
                    <span className="text-slate-400">Warm:</span>
                    <span className="font-mono text-amber-300">{activeConfig.warm_threshold}°C</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Hotspot:</span>
                    <span className="font-mono text-red-400">{activeConfig.hotspot_threshold}°C</span>
                  </div>
                </div>
              </div>
            </div>

            {/* Central Server Rack Rows / Floor Grid */}
            <div className="flex flex-1 flex-col justify-center">
              {!isCompactTopology ? (
                /* Detailed Rack-Aisle Containment View (matching reference visual rows) */
                <div className="flex flex-wrap items-stretch justify-center gap-5 py-2">
                  {racks.map((rack) => {
                    const rHosts = hostsByRack.get(rack.rack_id) || [];
                    return (
                      <div key={rack.rack_id} className="flex flex-col items-center">
                        {/* Rack Row Number Header matching reference 5 4 3 2 1 */}
                        <div className="mb-1.5 flex items-center gap-1.5">
                          <span className="font-mono text-sm font-bold text-slate-300">
                            R{rack.rack_id}
                          </span>
                          <span className="rounded bg-[#222938] px-1.5 py-0.5 font-mono text-[9px] text-slate-400">
                            {options.viewMode === "thermal"
                              ? `${rack.max_temperature_c.toFixed(1)}°C`
                              : `${rack.total_power_w.toFixed(0)}W`}
                          </span>
                        </div>

                        {/* Rack Frame with drop shadow */}
                        <div className="flex w-28 flex-col gap-1.5 rounded border-2 border-[#394256] bg-[#11151d] p-1.5 shadow-[0_10px_24px_rgba(0,0,0,0.65)]">
                          {rHosts
                            .slice()
                            .reverse() // Higher rack_slot at top (physical stack)
                            .map((host) => {
                              const bg = getHostColor(host);
                              const isSelected = selectedHostId === host.host_id;
                              return (
                                <button
                                  key={host.host_id}
                                  type="button"
                                  onClick={() =>
                                    setSelectedHostId(
                                      isSelected ? null : host.host_id
                                    )
                                  }
                                  onMouseEnter={(e) => {
                                    const rect = e.currentTarget.getBoundingClientRect();
                                    setHoveredHost({
                                      host,
                                      x: rect.left + rect.width / 2,
                                      y: rect.top,
                                    });
                                  }}
                                  onMouseLeave={() => setHoveredHost(null)}
                                  className={`relative flex flex-col justify-between rounded-sm border px-2 py-1.5 text-left transition-all duration-150 ${
                                    isSelected
                                      ? "border-white ring-2 ring-cyan-400"
                                      : host.is_hotspot
                                      ? "border-red-400 shadow-[0_0_12px_rgba(239,68,68,0.55)]"
                                      : "border-[#2e374a] hover:border-slate-300"
                                  }`}
                                  style={{ backgroundColor: bg }}
                                >
                                  <div className="flex items-center justify-between gap-1">
                                    <span className="font-mono text-[10px] font-bold text-white drop-shadow">
                                      {options.showHostLabels
                                        ? host.host_id
                                        : `H${host.rack_slot}`}
                                    </span>
                                    <span
                                      className={`h-2 w-2 rounded-full border border-black/30 ${
                                        host.is_hotspot
                                          ? "animate-pulse bg-red-300"
                                          : host.active_vm_count > 0
                                          ? "bg-emerald-300"
                                          : "bg-slate-400/50"
                                      }`}
                                    />
                                  </div>

                                  <div className="mt-1 flex items-center justify-between font-mono text-[10px] font-semibold text-white/95 drop-shadow">
                                    <span>
                                      {options.viewMode === "thermal"
                                        ? `${host.simulated_temperature_c.toFixed(1)}°C`
                                        : `${host.estimated_power_w.toFixed(0)}W`}
                                    </span>
                                    <span className="text-[9px] text-white/80">
                                      {host.active_vm_count}VM
                                    </span>
                                  </div>

                                  {/* Mini CPU & RAM resource bar */}
                                  <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-black/40">
                                    <div
                                      className="h-full bg-white/85"
                                      style={{
                                        width: `${Math.round(host.cpu_utilization * 100)}%`,
                                      }}
                                    />
                                  </div>
                                </button>
                              );
                            })}
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                /* Scalable Grid View for 11..50 Racks (up to 200 Hosts) */
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 md:grid-cols-5 lg:grid-cols-5">
                  {racks.map((rack) => {
                    const rHosts = hostsByRack.get(rack.rack_id) || [];
                    return (
                      <div
                        key={rack.rack_id}
                        className="rounded border border-[#343e52] bg-[#11151e] p-1.5 shadow-md"
                      >
                        <div className="mb-1 flex items-center justify-between px-0.5 font-mono text-[9px] text-slate-400">
                          <span className="font-bold text-slate-200">R{rack.rack_id}</span>
                          <span>
                            {options.viewMode === "thermal"
                              ? `${rack.max_temperature_c.toFixed(0)}°C`
                              : `${rack.total_power_w.toFixed(0)}W`}
                          </span>
                        </div>
                        <div className="grid grid-cols-2 gap-1">
                          {rHosts.map((host) => {
                            const bg = getHostColor(host);
                            const isSelected = selectedHostId === host.host_id;
                            return (
                              <button
                                key={host.host_id}
                                type="button"
                                onClick={() =>
                                  setSelectedHostId(
                                    isSelected ? null : host.host_id
                                  )
                                }
                                onMouseEnter={(e) => {
                                  const rect = e.currentTarget.getBoundingClientRect();
                                  setHoveredHost({
                                    host,
                                    x: rect.left + rect.width / 2,
                                    y: rect.top,
                                  });
                                }}
                                onMouseLeave={() => setHoveredHost(null)}
                                className={`h-6 rounded-sm border px-1 font-mono text-[9px] font-semibold text-white transition ${
                                  isSelected
                                    ? "border-white ring-1 ring-cyan-400"
                                    : host.is_hotspot
                                    ? "border-red-400"
                                    : "border-black/30 hover:border-white/70"
                                }`}
                                style={{ backgroundColor: bg }}
                              >
                                {options.viewMode === "thermal"
                                  ? `${host.simulated_temperature_c.toFixed(0)}°`
                                  : `${host.estimated_power_w.toFixed(0)}`}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>

          {/* Floor-Plan Footer: Color Scale Legend + Scientific Note */}
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[#2d3648] pt-2.5 text-[10px]">
            <div className="flex items-center gap-2">
              <span className="font-semibold text-slate-300">
                {options.viewMode === "thermal" ? "Thermal Scale:" : "Power Scale:"}
              </span>
              {options.viewMode === "thermal" ? (
                <div className="flex items-center gap-1.5">
                  <span className="font-mono text-blue-300">{options.tempMinC}°C</span>
                  <div
                    className="h-2.5 w-36 rounded-sm border border-[#3a4458]"
                    style={{
                      background:
                        "linear-gradient(to right, #2563eb, #06b6d4, #eab308, #f97316, #ef4444)",
                    }}
                  />
                  <span className="font-mono text-red-400">{options.tempMaxC}°C</span>
                  <span className="ml-1 text-slate-500">
                    (Blue: Cool · Cyan: Normal · Yellow: Elevated · Orange: High · Red: Hotspot)
                  </span>
                </div>
              ) : (
                <div className="flex items-center gap-1.5">
                  <span className="font-mono text-teal-300">{options.powerMinW}W</span>
                  <div
                    className="h-2.5 w-36 rounded-sm border border-[#3a4458]"
                    style={{
                      background:
                        "linear-gradient(to right, #0f766e, #14b8a6, #f59e0b, #f97316, #ef4444)",
                    }}
                  />
                  <span className="font-mono text-red-400">{options.powerMaxW}W</span>
                  <span className="ml-1 text-slate-500">
                    (Analytical host linear power model: P_idle + (P_max - P_idle) · u_actual)
                  </span>
                </div>
              )}
            </div>

            <div className="flex items-center gap-1 text-slate-500">
              <Info className="h-3 w-3 text-cyan-500" />
              <span>
                Analytical RC thermal simulation (not CFD / physical hardware sensors). Click any host to inspect.
              </span>
            </div>
          </div>
        </div>

        {/* Timeline Playback Scrubber when frame snapshots are available */}
        {hasFrameTimeline && result && (
          <div className="mx-auto mt-3 flex max-w-5xl items-center gap-3 rounded border border-[#2c3547] bg-[#1a202c] px-3.5 py-2 text-xs">
            <button
              type="button"
              onClick={() => {
                if (playbackIdx === null || playbackIdx >= result.timeseries.length - 1) {
                  setPlaybackIdx(0);
                }
                setIsPlayingTimeline((p) => !p);
              }}
              className="flex items-center gap-1 rounded bg-[#242c3d] px-2.5 py-1 text-[11px] font-medium text-cyan-300 hover:bg-[#2d374c]"
            >
              {isPlayingTimeline ? (
                <>
                  <Pause className="h-3 w-3" /> Pause
                </>
              ) : (
                <>
                  <Play className="h-3 w-3" /> Replay
                </>
              )}
            </button>
            <input
              type="range"
              min={0}
              max={result.timeseries.length - 1}
              value={playbackIdx ?? result.timeseries.length - 1}
              onChange={(e) => {
                setIsPlayingTimeline(false);
                setPlaybackIdx(Number(e.target.value));
              }}
              className="dc-slider flex-1"
            />
            <span className="font-mono text-[11px] text-slate-300">
              Step {playbackIdx ?? result.timeseries.length - 1} /{" "}
              {result.timeseries.length - 1}
            </span>
          </div>
        )}
      </div>

      {/* Hover Floating Tooltip */}
      {hoveredHost && (
        <div
          className="pointer-events-none fixed z-50 w-56 -translate-x-1/2 -translate-y-full rounded border border-[#3c4860] bg-[#121721]/95 p-2.5 text-[11px] shadow-2xl"
          style={{ left: hoveredHost.x, top: hoveredHost.y - 8 }}
        >
          <div className="mb-1 flex items-center justify-between border-b border-[#2a3344] pb-1">
            <span className="font-mono font-bold text-cyan-300">
              {hoveredHost.host.host_id}
            </span>
            <span className="font-mono text-slate-400">
              Slot {hoveredHost.host.rack_slot}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-x-2 gap-y-0.5 font-mono text-[10px]">
            <span className="text-slate-400">Temp:</span>
            <span className={hoveredHost.host.is_hotspot ? "text-red-400 font-bold" : "text-orange-300"}>
              {hoveredHost.host.simulated_temperature_c.toFixed(2)} °C
            </span>
            <span className="text-slate-400">Power:</span>
            <span className="text-amber-300">{hoveredHost.host.estimated_power_w.toFixed(1)} W</span>
            <span className="text-slate-400">CPU:</span>
            <span className="text-slate-200">
              {(hoveredHost.host.cpu_utilization * 100).toFixed(1)}% ({hoveredHost.host.used_cpu}/{hoveredHost.host.total_cpu})
            </span>
            <span className="text-slate-400">RAM:</span>
            <span className="text-slate-200">
              {(hoveredHost.host.ram_utilization * 100).toFixed(1)}% ({hoveredHost.host.used_ram}/{hoveredHost.host.total_ram}G)
            </span>
            <span className="text-slate-400">Disk I/O:</span>
            <span className="text-slate-200">
              {(hoveredHost.host.disk_io_utilization * 100).toFixed(1)}%
            </span>
            <span className="text-slate-400">Active VMs:</span>
            <span className="text-emerald-300">{hoveredHost.host.active_vm_count}</span>
          </div>
        </div>
      )}

      {/* Selected Host Detail Drawer */}
      {selectedHost && (
        <div className="border-t border-[#2c3547] bg-[#181e29] p-3.5 shadow-2xl">
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <Server className="h-4 w-4 text-cyan-400" />
              <div>
                <div className="flex items-center gap-2">
                  <h3 className="font-mono text-sm font-bold text-white">
                    Host {selectedHost.host_id}
                  </h3>
                  <span className="font-mono text-[11px] text-slate-400">
                    Rack {selectedHost.rack_id} · Slot {selectedHost.rack_slot}
                  </span>
                  {(() => {
                    const b = temperatureBadge(
                      selectedHost.simulated_temperature_c,
                      activeConfig.warm_threshold,
                      activeConfig.hotspot_threshold
                    );
                    return (
                      <span
                        className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${b.colorClass}`}
                      >
                        {b.label}
                      </span>
                    );
                  })()}
                </div>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setSelectedHostId(null)}
              className="rounded p-1 text-slate-400 hover:bg-[#252d3d] hover:text-white"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="mt-3 grid grid-cols-2 gap-3 text-xs sm:grid-cols-5">
            <div className="rounded border border-[#2a3344] bg-[#131822] p-2">
              <div className="flex items-center gap-1 text-[10px] text-slate-400">
                <Cpu className="h-3 w-3 text-cyan-400" /> CPU Utilisation
              </div>
              <div className="mt-1 font-mono text-sm font-bold text-slate-100">
                {(selectedHost.cpu_utilization * 100).toFixed(1)}%
              </div>
              <div className="font-mono text-[10px] text-slate-400">
                Used {selectedHost.used_cpu}/{selectedHost.total_cpu} · Free {selectedHost.available_cpu}
              </div>
            </div>

            <div className="rounded border border-[#2a3344] bg-[#131822] p-2">
              <div className="flex items-center gap-1 text-[10px] text-slate-400">
                <MemoryStick className="h-3 w-3 text-teal-400" /> RAM Utilisation
              </div>
              <div className="mt-1 font-mono text-sm font-bold text-slate-100">
                {(selectedHost.ram_utilization * 100).toFixed(1)}%
              </div>
              <div className="font-mono text-[10px] text-slate-400">
                Used {selectedHost.used_ram}/{selectedHost.total_ram} GB · Free {selectedHost.available_ram} GB
              </div>
            </div>

            <div className="rounded border border-[#2a3344] bg-[#131822] p-2">
              <div className="flex items-center gap-1 text-[10px] text-slate-400">
                <HardDrive className="h-3 w-3 text-sky-400" /> Disk I/O Util
              </div>
              <div className="mt-1 font-mono text-sm font-bold text-slate-100">
                {(selectedHost.disk_io_utilization * 100).toFixed(1)}%
              </div>
              <div className="font-mono text-[10px] text-slate-400">
                {selectedHost.used_disk_io.toFixed(0)} / {selectedHost.total_disk_io.toFixed(0)} KB/s
              </div>
            </div>

            <div className="rounded border border-[#2a3344] bg-[#131822] p-2">
              <div className="flex items-center gap-1 text-[10px] text-slate-400">
                <Flame className="h-3 w-3 text-orange-400" /> Temperature
              </div>
              <div className="mt-1 font-mono text-sm font-bold text-orange-300">
                {selectedHost.simulated_temperature_c.toFixed(2)} °C
              </div>
              <div className="font-mono text-[10px] text-slate-400">
                Inlet: {selectedHost.inlet_temperature_c.toFixed(2)} °C
              </div>
            </div>

            <div className="rounded border border-[#2a3344] bg-[#131822] p-2">
              <div className="flex items-center gap-1 text-[10px] text-slate-400">
                <Zap className="h-3 w-3 text-amber-400" /> Power & VMs
              </div>
              <div className="mt-1 font-mono text-sm font-bold text-amber-300">
                {selectedHost.estimated_power_w.toFixed(1)} W
              </div>
              <div className="font-mono text-[10px] text-slate-400">
                {selectedHost.active_vm_count} VMs · {selectedHost.energy_kwh.toFixed(4)} kWh
              </div>
            </div>
          </div>

          {selectedHost.active_vms.length > 0 && (
            <div className="mt-2.5 max-h-24 overflow-y-auto rounded border border-[#283142] bg-[#131822] p-2">
              <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                Assigned Active VMs ({selectedHost.active_vm_count})
              </div>
              <div className="flex flex-wrap gap-1.5">
                {selectedHost.active_vms.map((vm) => (
                  <span
                    key={vm.vm_id}
                    className="rounded border border-[#2e384b] bg-[#1c2331] px-2 py-0.5 font-mono text-[10px] text-slate-300"
                  >
                    VM {vm.vm_id}: {vm.cpu_demand}C/{vm.ram_demand}G ({vm.current_cpu_pct.toFixed(1)}%, {vm.remaining_duration}t left)
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
