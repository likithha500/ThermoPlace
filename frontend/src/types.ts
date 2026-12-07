export type AlgorithmId = "first_fit" | "random_feasible" | "q_learning";
export type FeatureSetId =
  | "cpu_ram"
  | "cpu_ram_disk_read"
  | "cpu_ram_disk_write"
  | "cpu_ram_disk";
export type QLearningMode = "eval" | "train";
export type NavSection = "simulator" | "optimization" | "comparison" | "history";
export type OptimizationObjectiveId =
  | "energy_kwh"
  | "thermal_imbalance"
  | "hotspot_events"
  | "rejection_rate"
  | "resource_balance";

export interface RewardWeightsConfig {
  w_success: number;
  w_reject: number;
  w_util: number;
  w_resource_balance: number;
  w_overload: number;
  overload_threshold: number;
  w_energy: number;
  w_temp: number;
  w_temp_delta: number;
  w_new_hotspot: number;
  w_hotspot_active: number;
  w_imbalance: number;
  w_disk_penalty: number;
  disk_saturation_threshold: number;
}

export interface SimulationConfig {
  name?: string | null;
  dataset_id: string;
  max_vms: number;
  arrival_rate: number;
  steps: number;
  seed: number;
  racks: number;
  hosts_per_rack: number;
  cpu_per_host: number;
  ram_per_host: number;
  disk_io_per_host: number;
  feature_set: FeatureSetId;
  ambient_temp: number;
  warm_threshold: number;
  hotspot_threshold: number;
  thermal_resistance: number;
  thermal_tau: number;
  recirculation_alpha: number;
  slot_height_beta: number;
  idle_power_w: number;
  max_power_w: number;
  step_interval_minutes: number;
  algorithm: AlgorithmId;
  q_learning_mode: QLearningMode;
  checkpoint_id?: string | null;
  episodes: number;
  learning_rate: number;
  discount_factor: number;
  initial_epsilon: number;
  min_epsilon: number;
  epsilon_decay: number;
  reward_weights: RewardWeightsConfig;
}

export interface DatasetInfo {
  id: string;
  label: string;
  relative_path: string;
  trace_count: number;
  sample_interval_minutes: number;
}

export interface CheckpointInfo {
  id: string;
  name: string;
  relative_path: string;
  version: string;
  compatible_v2: boolean;
  feature_set: string;
  state_dim: number;
  num_entries: number;
  training_episodes?: number | null;
  source_group: string;
  size_kb: number;
}

export interface MetaResponse {
  datasets: DatasetInfo[];
  checkpoints: CheckpointInfo[];
  algorithms: { id: AlgorithmId; label: string; description: string }[];
  feature_sets: { id: FeatureSetId; label: string }[];
  objectives: { id: OptimizationObjectiveId; label: string; unit: string }[];
  default_config: SimulationConfig;
  limitations: {
    pue_supported: boolean;
    pue_reason: string;
    cfd_supported: boolean;
    thermal_reason: string;
  };
}

export interface SavedPreset {
  id: string;
  name: string;
  description: string;
  created_at: string;
  config: SimulationConfig;
}

export interface HostVMInfo {
  vm_id: string;
  cpu_demand: number;
  ram_demand: number;
  disk_io_demand: number;
  current_cpu_pct: number;
  remaining_duration: number;
}

export interface HostState {
  host_id: string;
  rack_id: number;
  rack_slot: number;
  total_cpu: number;
  used_cpu: number;
  available_cpu: number;
  cpu_utilization: number;
  actual_cpu_utilization: number;
  total_ram: number;
  used_ram: number;
  available_ram: number;
  ram_utilization: number;
  total_disk_io: number;
  used_disk_io: number;
  used_disk_read: number;
  used_disk_write: number;
  available_disk_io: number;
  disk_io_utilization: number;
  actual_disk_io_utilization: number;
  simulated_temperature_c: number;
  inlet_temperature_c: number;
  is_hotspot: boolean;
  estimated_power_w: number;
  energy_kwh: number;
  idle_power_w: number;
  max_power_w: number;
  active_vm_count: number;
  active_vms: HostVMInfo[];
}

export interface RackState {
  rack_id: number;
  label: string;
  host_count: number;
  active_vm_count: number;
  total_power_w: number;
  total_energy_kwh: number;
  mean_temperature_c: number;
  max_temperature_c: number;
  cpu_utilization: number;
  ram_utilization: number;
  disk_io_utilization: number;
}

export interface TimeStepPoint {
  time_step: number;
  vms_arrived: number;
  vms_placed: number;
  vms_rejected: number;
  active_vms: number;
  mean_cpu_util: number;
  mean_actual_cpu_util: number;
  mean_ram_util: number;
  mean_disk_io_util: number;
  max_temp_c: number;
  min_temp_c: number;
  mean_temp_c: number;
  thermal_imbalance_std: number;
  hotspot_count: number;
  total_power_w: number;
  cumulative_energy_kwh: number;
  host_temperatures?: Record<string, number>;
}

export interface SimulationSummary {
  algorithm: string;
  total_steps: number;
  total_arrived_vms: number;
  total_placed_vms: number;
  total_rejected_vms: number;
  acceptance_rate: number;
  rejection_rate: number;
  peak_temperature_c: number;
  average_max_temperature_c: number;
  average_temperature_c: number;
  min_temperature_c: number;
  average_thermal_imbalance_std: number;
  peak_thermal_imbalance_std: number;
  cumulative_hotspot_events: number;
  steps_with_hotspots: number;
  average_cpu_utilization: number;
  average_actual_cpu_utilization: number;
  average_ram_utilization: number;
  average_total_power_w: number;
  peak_total_power_w: number;
  total_energy_kwh: number;
  step_interval_minutes: number;
  average_disk_io_utilization: number;
  peak_disk_io_utilization: number;
  average_disk_read_throughput_kbps: number;
  average_disk_write_throughput_kbps: number;
  disk_capacity_violations: number;
  disk_rejected_vms: number;
  cpu_only_rejections: number;
  ram_only_rejections: number;
  disk_only_rejections: number;
  combined_resource_rejections: number;
  fragmentation_rejections: number;
  aggregate_exhaustion_rejections: number;
  oversized_vm_rejections: number;
  fragmentation_rejection_percentage: number;
  rejection_category_counts: Record<string, number>;
  cumulative_reward: number | null;
  q_table_entries: number | null;
  total_q_updates: number;
  epsilon: number | null;
  execution_time_s: number;
  pue_supported: boolean;
  pue_note: string;
}

export interface TrainingEpisodeRecord {
  episode: number;
  cumulative_reward: number;
  avg_reward_per_decision: number;
  successful_placements: number;
  rejected_vms: number;
  total_hotspots: number;
  max_host_temperature: number;
  avg_host_temperature: number;
  thermal_imbalance: number;
  avg_cpu_utilization: number;
  avg_ram_utilization: number;
  epsilon: number;
  q_table_entries: number;
}

export interface SimulationResult {
  exp_id: string;
  name: string;
  created_at: string;
  status: string;
  source_type: string;
  phase_mode: string;
  checkpoint_ref?: string | null;
  execution_time_s: number;
  config: SimulationConfig;
  summary: SimulationSummary;
  racks: RackState[];
  hosts: HostState[];
  timeseries: TimeStepPoint[];
  training_history: TrainingEpisodeRecord[];
}

export interface JobStatusResponse<T = SimulationResult> {
  job_id: string;
  kind: "simulation" | "comparison";
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  phase: string;
  progress: number;
  current_step?: number;
  total_steps?: number;
  message: string;
  error?: string | null;
  result?: T | null;
}

export interface VisualizationOptions {
  viewMode: "thermal" | "power";
  showOptionsPanel: boolean;
  tempMinC: number;
  tempMaxC: number;
  powerMinW: number;
  powerMaxW: number;
  blendIntensity: number;
  showHostLabels: boolean;
  showUtilizationBars: boolean;
  pseudo3D: boolean;
}

export interface OptimizationTrial {
  trial_id: string;
  params: Record<string, number>;
  checkpoint_ref?: string | null;
  training_summary?: {
    episodes: number;
    final_training_reward: number;
    q_table_entries: number;
    history: TrainingEpisodeRecord[];
  } | null;
  seed_results: Array<Record<string, number>>;
  metrics: {
    acceptance_rate: number;
    rejection_rate: number;
    total_placed_vms: number;
    total_rejected_vms: number;
    average_cpu_utilization: number;
    average_ram_utilization: number;
    average_disk_io_utilization: number;
    resource_imbalance_score: number;
    peak_temperature_c: number;
    average_thermal_imbalance_std: number;
    cumulative_hotspot_events: number;
    average_total_power_w: number;
    energy_kwh: number;
    cumulative_reward: number;
  };
  execution_time_s: number;
  pareto_optimal: boolean;
  composite_score: number;
  rank: number;
}

export interface OptimizationJobResponse {
  opt_id: string;
  name: string;
  created_at: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  progress: number;
  completed_trials: number;
  total_trials: number;
  message: string;
  error?: string | null;
  request: {
    search_strategy: "grid" | "random";
    objectives: OptimizationObjectiveId[];
    algorithm: AlgorithmId;
    base_config: SimulationConfig;
    train_episodes: number;
    train_seed: number;
    eval_seeds: number[];
    max_configurations: number;
  };
  trials: OptimizationTrial[];
  pareto_ids: string[];
  best_per_objective: Record<string, { trial_id: string; value: number; params: Record<string, number> }>;
  tradeoff_disclaimer: string;
}

export interface HistoryItem {
  id: string;
  name: string;
  source_type: string;
  phase_mode: string;
  created_at: string;
  status: string;
  dataset_id: string;
  max_vms: number;
  steps: number;
  racks: number;
  hosts_per_rack: number;
  algorithm: string;
  feature_set: string;
  seed: number;
  checkpoint_ref?: string | null;
  execution_time_s?: number | null;
  summary: Partial<SimulationSummary> & Record<string, any>;
  reopenable: boolean;
}
