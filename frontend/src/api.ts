import type {
  HistoryItem,
  JobStatusResponse,
  MetaResponse,
  OptimizationJobResponse,
  SavedPreset,
  SimulationConfig,
  SimulationResult,
} from "./types";

const API_BASE = "/api";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    ...init,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      msg = body?.detail ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : msg;
    } catch {
      // ignore parse failure
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getMeta: () => requestJson<MetaResponse>("/meta"),

  getPresets: () => requestJson<{ presets: SavedPreset[] }>("/configs"),

  savePreset: (name: string, description: string, config: SimulationConfig) =>
    requestJson<{ preset: SavedPreset }>("/configs", {
      method: "POST",
      body: JSON.stringify({ name, description, config }),
    }),

  deletePreset: (presetId: string) =>
    requestJson<{ deleted: boolean }>(`/configs/${encodeURIComponent(presetId)}`, {
      method: "DELETE",
    }),

  startSimulation: (config: SimulationConfig) =>
    requestJson<JobStatusResponse<SimulationResult>>("/simulations", {
      method: "POST",
      body: JSON.stringify(config),
    }),

  getSimulationStatus: (jobId: string) =>
    requestJson<JobStatusResponse<SimulationResult>>(`/simulations/${encodeURIComponent(jobId)}`),

  cancelSimulation: (jobId: string) =>
    requestJson<JobStatusResponse<SimulationResult>>(`/simulations/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
    }),

  startComparison: (baseConfig: SimulationConfig, checkpointId?: string | null, qTrainEpisodes = 5) =>
    requestJson<JobStatusResponse<{ comparison_id: string; runs: SimulationResult[] }>>("/comparisons/run", {
      method: "POST",
      body: JSON.stringify({
        base_config: baseConfig,
        checkpoint_id: checkpointId || null,
        q_train_episodes: qTrainEpisodes,
      }),
    }),

  getComparisonStatus: (jobId: string) =>
    requestJson<JobStatusResponse<{ comparison_id: string; runs: SimulationResult[] }>>(
      `/simulations/${encodeURIComponent(jobId)}`
    ),

  startOptimization: (payload: Record<string, unknown>) =>
    requestJson<OptimizationJobResponse>("/optimizations", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listOptimizations: () => requestJson<{ optimizations: any[] }>("/optimizations"),

  getOptimizationStatus: (optId: string) =>
    requestJson<OptimizationJobResponse>(`/optimizations/${encodeURIComponent(optId)}`),

  cancelOptimization: (optId: string) =>
    requestJson<OptimizationJobResponse>(`/optimizations/${encodeURIComponent(optId)}/cancel`, {
      method: "POST",
    }),

  getHistory: () => requestJson<{ experiments: HistoryItem[] }>("/history"),

  getHistoryDetail: (expId: string) =>
    requestJson<SimulationResult>(`/history/${encodeURIComponent(expId)}`),

  getPhase5Summary: () => requestJson<Record<string, any>>("/phase5/summary"),
};
