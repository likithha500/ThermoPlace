"""Pydantic request and response schemas for the ThermoPlace FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator


AlgorithmType = Literal["first_fit", "random_feasible", "q_learning"]
FeatureSetType = Literal[
    "cpu_ram",
    "cpu_ram_disk_read",
    "cpu_ram_disk_write",
    "cpu_ram_disk",
]
QLearningModeType = Literal["eval", "train"]
OptimizationObjectiveType = Literal[
    "energy_kwh",
    "thermal_imbalance",
    "hotspot_events",
    "rejection_rate",
    "resource_balance",
]


class RewardWeightsConfig(BaseModel):
    """Tunable reward function weights matching src.qlearning.reward.RewardConfig."""

    w_success: float = Field(default=10.0, ge=0.0, le=100.0)
    w_reject: float = Field(default=10.0, ge=0.0, le=100.0)
    w_util: float = Field(default=0.0, ge=0.0, le=20.0)
    w_resource_balance: float = Field(default=1.5, ge=0.0, le=20.0)
    w_overload: float = Field(default=2.5, ge=0.0, le=20.0)
    overload_threshold: float = Field(default=0.85, ge=0.5, le=0.99)
    w_energy: float = Field(default=1.0, ge=0.0, le=20.0)
    w_temp: float = Field(default=4.0, ge=0.0, le=50.0)
    w_temp_delta: float = Field(default=2.0, ge=0.0, le=50.0)
    w_new_hotspot: float = Field(default=15.0, ge=0.0, le=100.0)
    w_hotspot_active: float = Field(default=5.0, ge=0.0, le=100.0)
    w_imbalance: float = Field(default=3.0, ge=0.0, le=50.0)
    w_disk_penalty: float = Field(default=2.0, ge=0.0, le=20.0)
    disk_saturation_threshold: float = Field(default=0.80, ge=0.5, le=0.99)


class SimulationRequest(BaseModel):
    """Validated simulation configuration payload bound to the Python engine."""

    name: Optional[str] = Field(default=None, max_length=120)

    # Workload
    dataset_id: str = Field(default="bitbrains_faststorage_2013_8", min_length=1, max_length=100)
    max_vms: int = Field(default=100, ge=1, le=1250)
    arrival_rate: float = Field(default=2.0, ge=0.0, le=20.0)
    steps: int = Field(default=150, ge=10, le=2000)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)

    # Datacenter topology & host capacities
    racks: int = Field(default=4, ge=1, le=50)
    hosts_per_rack: int = Field(default=4, ge=1, le=16)
    cpu_per_host: int = Field(default=16, ge=2, le=128)
    ram_per_host: int = Field(default=64, ge=4, le=512)
    disk_io_per_host: float = Field(default=100000.0, ge=1000.0, le=10_000_000.0)
    feature_set: FeatureSetType = Field(default="cpu_ram_disk")

    # Thermal parameters (ThermalConfig + StateDiscretizerConfig)
    ambient_temp: float = Field(default=25.0, ge=10.0, le=45.0)
    warm_threshold: float = Field(default=65.0, ge=30.0, le=95.0)
    hotspot_threshold: float = Field(default=75.0, ge=40.0, le=105.0)
    thermal_resistance: float = Field(default=0.13, ge=0.01, le=1.0)
    thermal_tau: float = Field(default=5.0, ge=0.5, le=60.0)
    recirculation_alpha: float = Field(default=0.003, ge=0.0, le=0.05)
    slot_height_beta: float = Field(default=0.5, ge=0.0, le=5.0)

    # Energy / Power curve parameters
    idle_power_w: float = Field(default=150.0, ge=20.0, le=500.0)
    max_power_w: float = Field(default=350.0, ge=50.0, le=1500.0)
    step_interval_minutes: float = Field(default=5.0, ge=0.5, le=60.0)

    # Algorithm & Q-Learning parameters
    algorithm: AlgorithmType = Field(default="q_learning")
    q_learning_mode: QLearningModeType = Field(default="eval")
    checkpoint_id: Optional[str] = Field(default=None, max_length=260)
    episodes: int = Field(default=5, ge=1, le=100)
    learning_rate: float = Field(default=0.1, ge=0.001, le=1.0)
    discount_factor: float = Field(default=0.95, ge=0.0, le=0.999)
    initial_epsilon: float = Field(default=1.0, ge=0.0, le=1.0)
    min_epsilon: float = Field(default=0.05, ge=0.0, le=1.0)
    epsilon_decay: float = Field(default=0.995, ge=0.5, le=1.0)
    reward_weights: RewardWeightsConfig = Field(default_factory=RewardWeightsConfig)

    @model_validator(mode="after")
    def validate_constraints(self) -> "SimulationRequest":
        if self.racks * self.hosts_per_rack > 200:
            raise ValueError("Total host count (racks * hosts_per_rack) must not exceed 200.")
        if self.max_power_w < self.idle_power_w:
            raise ValueError("max_power_w must be greater than or equal to idle_power_w.")
        if self.hotspot_threshold <= self.warm_threshold:
            raise ValueError("hotspot_threshold must be strictly greater than warm_threshold.")
        if self.warm_threshold <= self.ambient_temp:
            raise ValueError("warm_threshold must be strictly greater than ambient_temp.")
        if self.min_epsilon > self.initial_epsilon:
            raise ValueError("min_epsilon cannot exceed initial_epsilon.")
        return self


class SavePresetRequest(BaseModel):
    """Named simulation preset saved by user."""

    name: str = Field(min_length=1, max_length=80)
    description: Optional[str] = Field(default="", max_length=250)
    config: SimulationRequest


class ComparisonRequest(BaseModel):
    """Synchronized 3-way algorithm comparison under identical simulation conditions."""

    base_config: SimulationRequest
    checkpoint_id: Optional[str] = Field(default=None, max_length=260)
    q_train_episodes: int = Field(default=5, ge=1, le=50)


class OptimizationSearchRequest(BaseModel):
    """Optimization Lab parameter-search request."""

    name: Optional[str] = Field(default=None, max_length=120)
    search_strategy: Literal["grid", "random"] = Field(default="grid")
    objectives: List[OptimizationObjectiveType] = Field(
        default_factory=lambda: ["energy_kwh", "thermal_imbalance", "rejection_rate"],
        min_length=1,
    )
    algorithm: AlgorithmType = Field(default="q_learning")
    base_config: SimulationRequest = Field(default_factory=SimulationRequest)

    # Search space values
    learning_rates: List[float] = Field(default_factory=lambda: [0.05, 0.1])
    discount_factors: List[float] = Field(default_factory=lambda: [0.90, 0.95])
    initial_epsilons: List[float] = Field(default_factory=lambda: [1.0])
    epsilon_decays: List[float] = Field(default_factory=lambda: [0.99])
    w_temp_values: List[float] = Field(default_factory=lambda: [4.0])
    w_imbalance_values: List[float] = Field(default_factory=lambda: [3.0])
    w_new_hotspot_values: List[float] = Field(default_factory=lambda: [15.0])
    w_energy_values: List[float] = Field(default_factory=lambda: [1.0])
    w_resource_balance_values: List[float] = Field(default_factory=lambda: [1.5])
    w_disk_penalty_values: List[float] = Field(default_factory=lambda: [2.0])

    # Search budget & training/eval separation
    max_configurations: int = Field(default=6, ge=1, le=16)
    train_episodes: int = Field(default=4, ge=1, le=25)
    train_seed: int = Field(default=42, ge=0, le=2_147_483_647)
    eval_seeds: List[int] = Field(default_factory=lambda: [101, 102], min_length=1, max_length=5)

    @model_validator(mode="after")
    def validate_ranges(self) -> "OptimizationSearchRequest":
        for val in self.learning_rates:
            if not (0.001 <= val <= 1.0):
                raise ValueError("All learning_rates must be in [0.001, 1.0].")
        for val in self.discount_factors:
            if not (0.0 <= val <= 0.999):
                raise ValueError("All discount_factors must be in [0.0, 0.999].")
        for val in self.initial_epsilons:
            if not (0.0 <= val <= 1.0):
                raise ValueError("All initial_epsilons must be in [0.0, 1.0].")
        for val in self.epsilon_decays:
            if not (0.5 <= val <= 1.0):
                raise ValueError("All epsilon_decays must be in [0.5, 1.0].")
        if self.train_seed in self.eval_seeds:
            raise ValueError("eval_seeds must remain separate from train_seed to prevent data leakage.")
        return self
