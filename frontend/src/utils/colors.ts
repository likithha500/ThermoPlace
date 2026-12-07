/**
 * Maps temperature (°C) and power (W) values to consistent color scales
 * matching the dark data-center monitoring aesthetic:
 * Thermal: Blue (cool) -> Cyan (normal) -> Yellow (elevated) -> Orange (high) -> Red (hotspot)
 * Power: Deep Teal (idle/low) -> Cyan -> Amber -> Orange -> Red (peak)
 */

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * Math.max(0, Math.min(1, t));
}

function interpolateStops(
  ratio: number,
  stops: Array<[number, [number, number, number]]>
): [number, number, number] {
  const r = Math.max(0, Math.min(1, ratio));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (r >= t0 && r <= t1) {
      const local = (r - t0) / Math.max(1e-6, t1 - t0);
      return [
        Math.round(lerp(c0[0], c1[0], local)),
        Math.round(lerp(c0[1], c1[1], local)),
        Math.round(lerp(c0[2], c1[2], local)),
      ];
    }
  }
  return stops[stops.length - 1][1];
}

const THERMAL_STOPS: Array<[number, [number, number, number]]> = [
  [0.0, [37, 99, 235]],   // Blue (cool)
  [0.25, [6, 182, 212]],  // Cyan (normal)
  [0.52, [234, 179, 8]],  // Yellow (elevated)
  [0.78, [249, 115, 22]], // Orange (high)
  [1.0, [239, 68, 68]],   // Red (hotspot / critical)
];

const POWER_STOPS: Array<[number, [number, number, number]]> = [
  [0.0, [15, 118, 110]],  // Deep Teal
  [0.35, [20, 184, 166]], // Teal
  [0.65, [245, 158, 11]], // Amber
  [0.85, [249, 115, 22]], // Orange
  [1.0, [239, 68, 68]],   // Red
];

export function temperatureToColor(
  tempC: number,
  minC: number,
  maxC: number,
  opacity = 0.85
): string {
  const ratio = (tempC - minC) / Math.max(1.0, maxC - minC);
  const [r, g, b] = interpolateStops(ratio, THERMAL_STOPS);
  return `rgba(${r}, ${g}, ${b}, ${opacity})`;
}

export function powerToColor(
  powerW: number,
  minW: number,
  maxW: number,
  opacity = 0.85
): string {
  const ratio = (powerW - minW) / Math.max(1.0, maxW - minW);
  const [r, g, b] = interpolateStops(ratio, POWER_STOPS);
  return `rgba(${r}, ${g}, ${b}, ${opacity})`;
}

export function temperatureBadge(
  tempC: number,
  warmThreshold: number,
  hotspotThreshold: number
): { label: string; colorClass: string } {
  if (tempC >= hotspotThreshold) {
    return { label: "HOTSPOT", colorClass: "text-red-400 bg-red-500/15 border-red-500/40" };
  }
  if (tempC >= warmThreshold) {
    return { label: "ELEVATED", colorClass: "text-amber-300 bg-amber-500/15 border-amber-500/40" };
  }
  if (tempC >= warmThreshold - 12) {
    return { label: "NORMAL", colorClass: "text-cyan-300 bg-cyan-500/15 border-cyan-500/40" };
  }
  return { label: "COOL", colorClass: "text-blue-300 bg-blue-500/15 border-blue-500/40" };
}
