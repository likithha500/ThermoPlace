"""Tabular Q-Learning placement agent for intelligent VM scheduling.

Implements a tabular reinforcement learning agent for thermal-aware and
resource-constrained virtual machine (VM) placement in data centers.

State Representation:
- Incoming VM CPU requirement (discretized).
- Incoming VM RAM requirement (discretized).
- Candidate host CPU utilization (discretized).
- Candidate host RAM utilization (discretized).
- Candidate host simulated temperature (discretized).
- Overall data center thermal condition (discretized).

Action Space:
- Each eligible physical host in the data center constitutes an action.
- Only hosts satisfying CPU and RAM capacity constraints are eligible.

Q-Learning Update Rule:
    Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
    For terminal transitions:
    Q(s, a) <- Q(s, a) + alpha * [r - Q(s, a)]
"""

from dataclasses import dataclass
from datetime import datetime
import json
import logging
from pathlib import Path
import random
import shutil
from typing import Any, Dict, List, Optional, Tuple, Union

from src.placement.base import BasePlacementStrategy
from src.datacenter import DataCenter, Host
from src.workload import VM

logger = logging.getLogger(__name__)


@dataclass
class StateDiscretizerConfig:
    """Configurable bin thresholds for continuous state discretization.

    Attributes:
        vm_cpu_thresholds: Thresholds partitioning VM CPU demand (default: (2.0, 4.0)).
            <= 2 -> 'SMALL', <= 4 -> 'MEDIUM', > 4 -> 'LARGE'.
        vm_ram_thresholds: Thresholds partitioning VM RAM demand in GB (default: (4.0, 16.0)).
            <= 4 -> 'SMALL', <= 16 -> 'MEDIUM', > 16 -> 'LARGE'.
        host_cpu_thresholds: Thresholds partitioning host CPU utilization ratio in [0, 1] (default: (0.40, 0.70)).
            < 0.40 -> 'LOW', < 0.70 -> 'MEDIUM', >= 0.70 -> 'HIGH'.
        host_ram_thresholds: Thresholds partitioning host RAM utilization ratio in [0, 1] (default: (0.40, 0.70)).
            < 0.40 -> 'LOW', < 0.70 -> 'MEDIUM', >= 0.70 -> 'HIGH'.
        host_disk_thresholds: Thresholds partitioning host disk utilization ratio in [0, 1] (default: (0.40, 0.70)).
            < 0.40 -> 'LOW', < 0.70 -> 'MEDIUM', >= 0.70 -> 'HIGH'.
        host_temp_thresholds: Thresholds partitioning host temperature in °C (default: (55.0, 65.0, 75.0)).
            < 55.0 -> 'COOL', < 65.0 -> 'NORMAL', < 75.0 -> 'WARM', >= 75.0 -> 'HOT'.
        hotspot_threshold_c: Temperature threshold defining critical hotspots in °C (default: 75.0).
        warm_threshold_c: Temperature threshold defining warm state in °C (default: 65.0).
    """
    vm_cpu_thresholds: Tuple[float, float] = (2.0, 4.0)
    vm_ram_thresholds: Tuple[float, float] = (4.0, 16.0)
    vm_disk_thresholds: Tuple[float, float] = (1000.0, 10000.0)
    host_cpu_thresholds: Tuple[float, float] = (0.40, 0.70)
    host_ram_thresholds: Tuple[float, float] = (0.40, 0.70)
    host_disk_thresholds: Tuple[float, float] = (0.40, 0.70)
    host_temp_thresholds: Tuple[float, float, float] = (55.0, 65.0, 75.0)
    hotspot_threshold_c: float = 75.0
    warm_threshold_c: float = 65.0


class QTable(dict):
    """Sparse dictionary-based Q-table for state-action values.

    Defaults unseen state-action pairs to Q-value 0.0. Supports normalized
    lookup for Host instances and host identifier keys.
    """

    def __missing__(self, key: Any) -> float:
        return 0.0

    def __getitem__(self, key: Any) -> float:
        norm_key = self._normalize_key(key)
        if norm_key in self:
            return super().__getitem__(norm_key)
        return 0.0

    def __setitem__(self, key: Any, value: float) -> None:
        norm_key = self._normalize_key(key)
        super().__setitem__(norm_key, float(value))

    def get(self, key: Any, default: float = 0.0) -> float:
        norm_key = self._normalize_key(key)
        return super().get(norm_key, default)

    @staticmethod
    def _normalize_key(key: Any) -> Any:
        if isinstance(key, tuple) and len(key) == 2:
            state, action = key
            action_id = action.host_id if hasattr(action, "host_id") else action
            return (state, action_id)
        return key


class QLearningPlacementAgent(BasePlacementStrategy):
    """Tabular Q-Learning agent for intelligent, thermal-aware VM placement."""

    REJECT_ACTION = "REJECT"
    CHECKPOINT_VERSION = "2.0"
    ACTION_SPACE_SPEC = "eligible_hosts_plus_reject"

    @staticmethod
    def state_schema_for_features(feature_set: str) -> Tuple[str, ...]:
        """Returns the ordered field names defining the state tuple for a feature set."""
        if feature_set == "cpu_ram":
            return (
                "vm_cpu",
                "vm_ram",
                "host_cpu",
                "host_ram",
                "host_temp",
                "dc_thermal",
            )
        return (
            "vm_cpu",
            "vm_ram",
            "vm_disk",
            "host_cpu",
            "host_ram",
            "host_disk",
            "host_temp",
            "dc_thermal",
        )

    def get_state_schema(self, feature_set: Optional[str] = None) -> Tuple[str, ...]:
        """Returns the ordered state feature schema for this agent."""
        fs = feature_set if feature_set is not None else self.feature_set
        return self.state_schema_for_features(fs)

    def get_state_dim(self, feature_set: Optional[str] = None) -> int:
        """Returns expected state tuple length for this agent."""
        return len(self.get_state_schema(feature_set))

    def __init__(
        self,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 1.0,
        min_epsilon: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: Optional[int] = None,
        state_config: Optional[StateDiscretizerConfig] = None,
        name: str = "Q-Learning",
        feature_set: str = "cpu_ram",
    ):
        """Initializes the Q-Learning placement agent with hyperparameters.

        Args:
            learning_rate: Step size alpha in [0, 1] for value updates (default: 0.1).
            discount_factor: Discount factor gamma in [0, 1] for future rewards (default: 0.95).
            epsilon: Initial exploration rate epsilon in [0, 1] (default: 1.0).
            min_epsilon: Lower bound for epsilon after decay (default: 0.05).
            epsilon_decay: Multiplicative decay factor applied per decay step (default: 0.995).
            seed: Optional integer seed for pseudo-random number generation.
            state_config: Optional discretization thresholds configuration.
            name: Human-readable name for placement strategy reports (default: 'Q-Learning').
            feature_set: Resource feature set ('cpu_ram', 'cpu_ram_disk', etc.; default: 'cpu_ram').
        """
        super().__init__(name=name)
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.min_epsilon = min_epsilon
        self.epsilon_decay = epsilon_decay
        self.seed = seed
        self.rng = random.Random(seed)
        self.state_config = state_config or StateDiscretizerConfig()
        self.q_table: QTable = QTable()
        self.feature_set = feature_set

    # -------------------------------------------------------------------------
    # 1. State Discretization
    # -------------------------------------------------------------------------

    def discretize_state(
        self,
        vm: Optional[Union[VM, int, float]] = None,
        host: Optional[Union[Host, float]] = None,
        datacenter: Optional[DataCenter] = None,
        *,
        vm_cpu: Optional[float] = None,
        vm_ram: Optional[float] = None,
        vm_disk: Optional[float] = None,
        host_cpu: Optional[float] = None,
        host_ram: Optional[float] = None,
        host_disk: Optional[float] = None,
        host_temp: Optional[float] = None,
        dc_thermal: Optional[str] = None,
        feature_set: Optional[str] = None,
    ) -> Tuple:
        """Discretizes continuous placement features into categorical state bins.

        Accepts either entity objects (VM, Host, DataCenter) or explicit numeric values.

        Features for 'cpu_ram' (6-tuple):
            (vm_cpu, vm_ram, host_cpu, host_ram, host_temp, dc_thermal)

        Features for disk-enabled modes (8-tuple):
            (vm_cpu, vm_ram, vm_disk, host_cpu, host_ram, host_disk, host_temp, dc_thermal)
        """
        cfg = self.state_config
        active_fs = feature_set if feature_set is not None else self.feature_set

        # 1. Extract VM CPU requirement
        if vm_cpu is None:
            if isinstance(vm, VM):
                vm_cpu = float(vm.cpu_demand)
            elif isinstance(vm, (int, float)):
                vm_cpu = float(vm)
            else:
                vm_cpu = 0.0

        if vm_cpu <= cfg.vm_cpu_thresholds[0]:
            bin_vm_cpu = "SMALL"
        elif vm_cpu <= cfg.vm_cpu_thresholds[1]:
            bin_vm_cpu = "MEDIUM"
        else:
            bin_vm_cpu = "LARGE"

        # 2. Extract VM RAM requirement
        if vm_ram is None:
            if isinstance(vm, VM):
                vm_ram = float(vm.ram_demand)
            elif isinstance(vm, (int, float)):
                vm_ram = float(vm)
            else:
                vm_ram = 0.0

        if vm_ram <= cfg.vm_ram_thresholds[0]:
            bin_vm_ram = "SMALL"
        elif vm_ram <= cfg.vm_ram_thresholds[1]:
            bin_vm_ram = "MEDIUM"
        else:
            bin_vm_ram = "LARGE"

        # 3. Extract Candidate Host CPU utilization
        if host_cpu is None:
            if isinstance(host, Host):
                host_cpu = float(host.cpu_utilization)
            elif isinstance(host, (int, float)):
                host_cpu = float(host)
            else:
                host_cpu = 0.0

        if host_cpu < cfg.host_cpu_thresholds[0]:
            bin_host_cpu = "LOW"
        elif host_cpu < cfg.host_cpu_thresholds[1]:
            bin_host_cpu = "MEDIUM"
        else:
            bin_host_cpu = "HIGH"

        # 4. Extract Candidate Host RAM utilization
        if host_ram is None:
            if isinstance(host, Host):
                host_ram = float(host.ram_utilization)
            elif isinstance(host, (int, float)):
                host_ram = float(host)
            else:
                host_ram = 0.0

        if host_ram < cfg.host_ram_thresholds[0]:
            bin_host_ram = "LOW"
        elif host_ram < cfg.host_ram_thresholds[1]:
            bin_host_ram = "MEDIUM"
        else:
            bin_host_ram = "HIGH"

        # 5. Extract Candidate Host Temperature (4 bins: COOL, NORMAL, WARM, HOT)
        if host_temp is None:
            if isinstance(host, Host):
                host_temp = float(host.simulated_temperature_c)
            elif isinstance(host, (int, float)):
                host_temp = float(host)
            else:
                host_temp = 25.0

        if host_temp < cfg.host_temp_thresholds[0]:
            bin_host_temp = "COOL"
        elif host_temp < cfg.host_temp_thresholds[1]:
            bin_host_temp = "NORMAL"
        elif host_temp < cfg.host_temp_thresholds[2]:
            bin_host_temp = "WARM"
        else:
            bin_host_temp = "HOT"

        # 6. Extract Overall Datacenter Thermal Condition (3 bins: COOL, MODERATE, CRITICAL)
        if dc_thermal is not None:
            bin_dc_thermal = str(dc_thermal)
        elif datacenter is not None and datacenter.hosts:
            host_temps = [h.simulated_temperature_c for h in datacenter.hosts]
            max_t = max(host_temps) if host_temps else 25.0

            if max_t >= cfg.hotspot_threshold_c:
                bin_dc_thermal = "CRITICAL"
            elif max_t >= cfg.warm_threshold_c:
                bin_dc_thermal = "MODERATE"
            else:
                bin_dc_thermal = "COOL"
        else:
            bin_dc_thermal = "COOL"

        if active_fs == "cpu_ram":
            return (bin_vm_cpu, bin_vm_ram, bin_host_cpu, bin_host_ram, bin_host_temp, bin_dc_thermal)

        # 7. Extract Incoming VM Disk demand for disk-aware features
        if vm_disk is None:
            if isinstance(vm, VM):
                if active_fs == "cpu_ram_disk_read":
                    vm_disk = float(getattr(vm, "disk_read_demand", 0.0))
                elif active_fs == "cpu_ram_disk_write":
                    vm_disk = float(getattr(vm, "disk_write_demand", 0.0))
                else:
                    vm_disk = float(getattr(vm, "disk_io_demand", 0.0))
            else:
                vm_disk = 0.0

        if vm_disk <= cfg.vm_disk_thresholds[0]:
            bin_vm_disk = "SMALL"
        elif vm_disk <= cfg.vm_disk_thresholds[1]:
            bin_vm_disk = "MEDIUM"
        else:
            bin_vm_disk = "LARGE"

        # 8. Extract Candidate Host Disk utilization for disk-aware features
        if host_disk is None:
            if isinstance(host, Host):
                if active_fs == "cpu_ram_disk_read":
                    host_disk = float(host.disk_read_utilization)
                elif active_fs == "cpu_ram_disk_write":
                    host_disk = float(host.disk_write_utilization)
                else:
                    host_disk = float(host.disk_io_utilization)
            elif isinstance(host, (int, float)):
                host_disk = float(host)
            else:
                host_disk = 0.0

        host_disk = min(1.0, max(0.0, float(host_disk)))
        if host_disk < cfg.host_disk_thresholds[0]:
            bin_host_disk = "LOW"
        elif host_disk < cfg.host_disk_thresholds[1]:
            bin_host_disk = "MEDIUM"
        else:
            bin_host_disk = "HIGH"

        return (
            bin_vm_cpu,
            bin_vm_ram,
            bin_vm_disk,
            bin_host_cpu,
            bin_host_ram,
            bin_host_disk,
            bin_host_temp,
            bin_dc_thermal,
        )

    # -------------------------------------------------------------------------
    # 2. Eligible-Host Identification
    # -------------------------------------------------------------------------

    def get_eligible_hosts(self, vm: VM, datacenter: DataCenter) -> List[Host]:
        """Identifies physical hosts with sufficient capacity across enabled resources.

        Args:
            vm: Virtual Machine requesting placement.
            datacenter: Physical data center topology and allocation state.

        Returns:
            List of Host instances capable of accommodating the VM.
        """
        return [
            host for host in datacenter.hosts
            if host.can_accommodate(vm, feature_set=self.feature_set)
        ]

    def discretize_rejection_state(
        self,
        vm: VM,
        datacenter: Optional[DataCenter] = None,
    ) -> Tuple:
        """Builds a discretized state tuple representing a rejection decision context."""
        if datacenter is not None and datacenter.hosts:
            n_hosts = len(datacenter.hosts)
            avg_cpu = sum(h.cpu_utilization for h in datacenter.hosts) / n_hosts
            avg_ram = sum(h.ram_utilization for h in datacenter.hosts) / n_hosts
            avg_temp = sum(h.simulated_temperature_c for h in datacenter.hosts) / n_hosts
            if self.feature_set == "cpu_ram_disk_read":
                avg_disk = sum(h.disk_read_utilization for h in datacenter.hosts) / n_hosts
            elif self.feature_set == "cpu_ram_disk_write":
                avg_disk = sum(h.disk_write_utilization for h in datacenter.hosts) / n_hosts
            else:
                avg_disk = sum(h.disk_io_utilization for h in datacenter.hosts) / n_hosts
        else:
            avg_cpu = 0.0
            avg_ram = 0.0
            avg_disk = 0.0
            avg_temp = 25.0

        return self.discretize_state(
            vm=vm,
            datacenter=datacenter,
            host_cpu=avg_cpu,
            host_ram=avg_ram,
            host_disk=avg_disk,
            host_temp=avg_temp,
        )

    def build_next_state_actions(
        self,
        vm: VM,
        datacenter: DataCenter,
    ) -> Tuple[Dict[Any, Tuple], List[Any]]:
        """Builds per-action next states and feasible next actions for an arriving VM."""
        eligible_hosts = self.get_eligible_hosts(vm, datacenter)
        if eligible_hosts:
            next_states = {
                h.host_id: self.discretize_state(vm, h, datacenter)
                for h in eligible_hosts
            }
            return next_states, [h.host_id for h in eligible_hosts]

        rej_state = self.discretize_rejection_state(vm, datacenter)
        return {self.REJECT_ACTION: rej_state}, [self.REJECT_ACTION]

    # -------------------------------------------------------------------------
    # 3. Q-Value Lookup & Modification
    # -------------------------------------------------------------------------

    def get_q_value(self, state: Any, action: Any) -> float:
        """Retrieves the Q-value for a state-action pair, defaulting to 0.0 for unseen pairs.

        Args:
            state: Discretized state representation.
            action: Selected action (e.g. host_id string or Host instance).

        Returns:
            Current numeric Q-value Q(s, a).
        """
        action_key = action.host_id if hasattr(action, "host_id") else action
        return self.q_table[(state, action_key)]

    def set_q_value(self, state: Any, action: Any, value: float) -> None:
        """Sets the Q-value for a state-action pair.

        Args:
            state: Discretized state representation.
            action: Action identifier or Host instance.
            value: New numeric Q-value to store.
        """
        action_key = action.host_id if hasattr(action, "host_id") else action
        self.q_table[(state, action_key)] = float(value)

    # -------------------------------------------------------------------------
    # 4. Action Selection (Epsilon-Greedy Policy)
    # -------------------------------------------------------------------------

    def select_action(self, state: Any, eligible_actions: List[Any]) -> Optional[Any]:
        """Selects an action from candidate eligible actions using epsilon-greedy policy.

        Args:
            state: Discretized state representation.
            eligible_actions: List of valid candidate actions (e.g. host IDs).

        Returns:
            Selected action, or None if eligible_actions is empty.
        """
        if not eligible_actions:
            return None

        # Exploration: choose random eligible action
        if self.rng.random() < self.epsilon:
            return self.rng.choice(eligible_actions)

        # Exploitation (greedy): choose eligible action with highest Q-value
        best_action = eligible_actions[0]
        best_q = self.get_q_value(state, best_action)

        for action in eligible_actions[1:]:
            q = self.get_q_value(state, action)
            if q > best_q:
                best_q = q
                best_action = action

        return best_action

    def select_host(self, vm: VM, datacenter: DataCenter) -> Optional[Host]:
        """Selects a host machine for VM placement under capacity constraints.

        Implements BasePlacementStrategy.select_host(). Considers only eligible hosts
        satisfying both CPU and RAM capacity. Uses epsilon-greedy policy.

        Args:
            vm: Virtual Machine requesting placement.
            datacenter: Current state of the data center.

        Returns:
            The selected Host instance if capacity allows, or None if rejected.
        """
        eligible_hosts = self.get_eligible_hosts(vm, datacenter)
        if not eligible_hosts:
            return None

        # Exploration: pick a random eligible host
        if self.rng.random() < self.epsilon:
            return self.rng.choice(eligible_hosts)

        # Exploitation (greedy): select eligible host with the highest Q-value
       # Exploitation with seeded random tie-breaking
        best_q = float("-inf")
        best_hosts = []

        for host in eligible_hosts:
            state_host = self.discretize_state(
                vm, host, datacenter
            )

            q = self.get_q_value(
                state_host, host.host_id
            )

            if q > best_q:
                best_q = q
                best_hosts = [host]

            elif q == best_q:
                best_hosts.append(host)

        return self.rng.choice(best_hosts)

    # -------------------------------------------------------------------------
    # 5. Q-Learning Update
    # -------------------------------------------------------------------------

    def update(
        self,
        state: Any,
        action: Any,
        reward: float,
        next_state: Optional[Any] = None,
        terminal: bool = False,
        next_eligible_actions: Optional[List[Any]] = None,
    ) -> float:
        """Executes standard tabular Q-learning Bellman update:

            Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]

        For terminal transitions (or when next_state is None), the future Q term
        is not included:
            Q(s, a) <- Q(s, a) + alpha * [r - Q(s, a)]

        Args:
            state: Current state s.
            action: Selected action a.
            reward: Immediate scalar reward r received.
            next_state: Resulting state s' (optional).
            terminal: Whether this transition leads to a terminal state (default: False).
            next_eligible_actions: Optional list of candidate actions available in s'.

        Returns:
            The updated Q-value Q(s, a).
        """
        action_key = action.host_id if hasattr(action, "host_id") else action
        current_q = self.get_q_value(state, action_key)

        if terminal or next_state is None:
            max_future_q = 0.0
        elif next_eligible_actions is not None:
            if len(next_eligible_actions) > 0:
                if isinstance(next_state, dict):
                    future_qs = []
                    for a_next in next_eligible_actions:
                        a_key = a_next.host_id if hasattr(a_next, "host_id") else a_next
                        if a_key in next_state:
                            future_qs.append(self.get_q_value(next_state[a_key], a_key))
                    max_future_q = max(future_qs) if future_qs else 0.0
                else:
                    max_future_q = max(
                        self.get_q_value(next_state, a_next)
                        for a_next in next_eligible_actions
                    )
            else:
                max_future_q = 0.0
        else:
            if isinstance(next_state, dict):
                future_qs = [
                    self.get_q_value(s_a, a_k)
                    for a_k, s_a in next_state.items()
                ]
                max_future_q = max(future_qs) if future_qs else 0.0
            else:
                # Query known actions in Q-table for next_state
                known_qs = [
                    val for (s_k, _), val in self.q_table.items()
                    if s_k == next_state
                ]
                max_future_q = max(known_qs) if known_qs else 0.0

        td_target = reward + (0.0 if terminal else self.discount_factor * max_future_q)
        td_error = td_target - current_q
        new_q = current_q + self.learning_rate * td_error

        self.set_q_value(state, action_key, new_q)
        return new_q

    def train_step(
        self,
        state: Any,
        action: Any,
        reward: float,
        next_state: Optional[Any] = None,
        done: bool = False,
        next_actions: Optional[List[Any]] = None,
    ) -> float:
        """Executes a training step. Alias for update() preserving interface compatibility."""
        return self.update(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            terminal=done,
            next_eligible_actions=next_actions,
        )

    # -------------------------------------------------------------------------
    # 6. Exploration Decay & Maintenance
    # -------------------------------------------------------------------------

    def decay_epsilon(self) -> float:
        """Decays exploration parameter epsilon down to min_epsilon.

        Equation:
            epsilon <- max(min_epsilon, epsilon * epsilon_decay)

        Returns:
            The new epsilon value.
        """
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def reset_q_table(self) -> None:
        """Clears all stored entries in the Q-table."""
        self.q_table.clear()

    # -------------------------------------------------------------------------
    # 7. Model Persistence (Save / Load)
    # -------------------------------------------------------------------------

    # @flows QLearningPlacementAgent -> FileSystem via JSON -- "Saves trained Q-table and metadata to disk"
    # @handles model_weights on QLearningPlacementAgent -- "Serializes discrete state-action Q-table safely"
    def save(
        self,
        file_path: Union[str, Path],
        metadata: Optional[Dict[str, Any]] = None,
        backup_existing: bool = True,
    ) -> Optional[Path]:
        """Saves the trained Q-table, state/action schema, and hyperparameters to JSON.

        If ``file_path`` already exists and ``backup_existing`` is True, copies the
        prior checkpoint to a timestamped backup file before writing the new one.

        Args:
            file_path: Output file path (e.g. 'models/qlearning/q_table.json').
            metadata: Optional additional training metadata or context dict.
            backup_existing: Whether to create a timestamped backup before overwriting.

        Returns:
            Path to the backup file if one was created, otherwise None.
        """
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        backup_path: Optional[Path] = None
        if backup_existing and path.exists():
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            backup_path = path.parent / f"{path.stem}_backup_{ts}{path.suffix}"
            shutil.copy2(path, backup_path)

        # Serialize Q-table non-zero entries
        entries = []
        for (state, action), q_val in sorted(self.q_table.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))):
            if abs(q_val) > 1e-9:
                entries.append({
                    "state": list(state),
                    "action": str(action),
                    "q_value": float(q_val),
                })

        cfg = self.state_config
        state_cfg_dict = {
            "vm_cpu_thresholds": list(cfg.vm_cpu_thresholds),
            "vm_ram_thresholds": list(cfg.vm_ram_thresholds),
            "vm_disk_thresholds": list(cfg.vm_disk_thresholds),
            "host_cpu_thresholds": list(cfg.host_cpu_thresholds),
            "host_ram_thresholds": list(cfg.host_ram_thresholds),
            "host_disk_thresholds": list(cfg.host_disk_thresholds),
            "host_temp_thresholds": list(cfg.host_temp_thresholds),
            "hotspot_threshold_c": float(cfg.hotspot_threshold_c),
            "warm_threshold_c": float(cfg.warm_threshold_c),
        }

        hyperparameters = {
            "learning_rate": float(self.learning_rate),
            "discount_factor": float(self.discount_factor),
            "epsilon": float(self.epsilon),
            "min_epsilon": float(self.min_epsilon),
            "epsilon_decay": float(self.epsilon_decay),
            "seed": self.seed,
        }

        state_schema = list(self.get_state_schema())
        payload = {
            "version": self.CHECKPOINT_VERSION,
            "algorithm": "Q-Learning",
            "feature_set": self.feature_set,
            "state_dim": len(state_schema),
            "state_schema": state_schema,
            "action_space": self.ACTION_SPACE_SPEC,
            "hyperparameters": hyperparameters,
            "state_config": state_cfg_dict,
            "training_metadata": metadata or {},
            "num_entries": len(entries),
            "entries": entries,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return backup_path

    @classmethod
    def _validate_checkpoint_payload(
        cls,
        payload: Any,
        file_path: Union[str, Path],
        expected_feature_set: str,
        expected_state_config: StateDiscretizerConfig,
    ) -> None:
        """Validates checkpoint schema version, state/action representation, and thresholds."""
        if not isinstance(payload, dict) or "entries" not in payload or not isinstance(payload["entries"], list):
            raise ValueError(f"Invalid Q-table model file format in '{file_path}'. Missing 'entries' list.")

        saved_version = str(payload.get("version", ""))
        if saved_version != cls.CHECKPOINT_VERSION:
            raise ValueError(
                f"Incompatible checkpoint schema version in '{file_path}': "
                f"saved='{saved_version or 'missing'}', expected='{cls.CHECKPOINT_VERSION}'"
            )

        saved_features = payload.get("feature_set", "cpu_ram")
        if saved_features != expected_feature_set:
            raise ValueError(
                f"Incompatible feature set in '{file_path}': "
                f"saved='{saved_features}', agent='{expected_feature_set}'"
            )

        expected_schema = cls.state_schema_for_features(expected_feature_set)
        expected_dim = len(expected_schema)

        if "state_dim" in payload and int(payload["state_dim"]) != expected_dim:
            raise ValueError(
                f"Incompatible state dimension in '{file_path}': "
                f"saved={payload['state_dim']}, expected={expected_dim}"
            )
        if "state_schema" in payload and tuple(payload["state_schema"]) != expected_schema:
            raise ValueError(
                f"Incompatible state schema in '{file_path}': "
                f"saved={payload['state_schema']}, expected={list(expected_schema)}"
            )
        if "action_space" in payload and payload["action_space"] != cls.ACTION_SPACE_SPEC:
            raise ValueError(
                f"Incompatible action space in '{file_path}': "
                f"saved='{payload['action_space']}', expected='{cls.ACTION_SPACE_SPEC}'"
            )

        if "state_config" in payload:
            saved_sc = payload["state_config"]
            cfg = expected_state_config
            mismatches = []
            if tuple(saved_sc.get("vm_cpu_thresholds", [])) != tuple(cfg.vm_cpu_thresholds):
                mismatches.append(
                    f"vm_cpu_thresholds (saved: {saved_sc.get('vm_cpu_thresholds')}, current: {cfg.vm_cpu_thresholds})"
                )
            if tuple(saved_sc.get("vm_ram_thresholds", [])) != tuple(cfg.vm_ram_thresholds):
                mismatches.append(
                    f"vm_ram_thresholds (saved: {saved_sc.get('vm_ram_thresholds')}, current: {cfg.vm_ram_thresholds})"
                )
            if expected_feature_set != "cpu_ram":
                if tuple(saved_sc.get("vm_disk_thresholds", [])) != tuple(cfg.vm_disk_thresholds):
                    mismatches.append(
                        f"vm_disk_thresholds (saved: {saved_sc.get('vm_disk_thresholds')}, current: {cfg.vm_disk_thresholds})"
                    )
                if tuple(saved_sc.get("host_disk_thresholds", [])) != tuple(cfg.host_disk_thresholds):
                    mismatches.append(
                        f"host_disk_thresholds (saved: {saved_sc.get('host_disk_thresholds')}, current: {cfg.host_disk_thresholds})"
                    )
            if tuple(saved_sc.get("host_cpu_thresholds", [])) != tuple(cfg.host_cpu_thresholds):
                mismatches.append(
                    f"host_cpu_thresholds (saved: {saved_sc.get('host_cpu_thresholds')}, current: {cfg.host_cpu_thresholds})"
                )
            if tuple(saved_sc.get("host_ram_thresholds", [])) != tuple(cfg.host_ram_thresholds):
                mismatches.append(
                    f"host_ram_thresholds (saved: {saved_sc.get('host_ram_thresholds')}, current: {cfg.host_ram_thresholds})"
                )
            if tuple(saved_sc.get("host_temp_thresholds", [])) != tuple(cfg.host_temp_thresholds):
                mismatches.append(
                    f"host_temp_thresholds (saved: {saved_sc.get('host_temp_thresholds')}, current: {cfg.host_temp_thresholds})"
                )
            if float(saved_sc.get("hotspot_threshold_c", -1)) != float(cfg.hotspot_threshold_c):
                mismatches.append(
                    f"hotspot_threshold_c (saved: {saved_sc.get('hotspot_threshold_c')}, current: {cfg.hotspot_threshold_c})"
                )

            if mismatches:
                raise ValueError(
                    f"Incompatible state configuration in '{file_path}':\n  " + "\n  ".join(mismatches)
                )

        for idx, entry in enumerate(payload["entries"]):
            if not isinstance(entry, dict) or "state" not in entry or "action" not in entry or "q_value" not in entry:
                raise ValueError(f"Malformed Q-table entry at index {idx} in '{file_path}'.")
            if not isinstance(entry["state"], (list, tuple)) or len(entry["state"]) != expected_dim:
                raise ValueError(
                    f"Incompatible Q-table entry state length at index {idx} in '{file_path}': "
                    f"got {len(entry['state']) if isinstance(entry['state'], (list, tuple)) else 'invalid'}, expected {expected_dim}."
                )

    # @flows FileSystem -> QLearningPlacementAgent via JSON -- "Loads trained Q-table and validates schema"
    # @handles model_weights on QLearningPlacementAgent -- "Deserializes discrete state-action Q-table safely"
    # @validates #qtable-schema for QLearningPlacementAgent -- "Validates state configuration thresholds before deserialization"
    def load(
        self,
        file_path: Union[str, Path],
        validate_config: bool = True,
        restore_hyperparameters: bool = False,
    ) -> None:
        """Loads a saved Q-table from a JSON checkpoint into this agent.

        Args:
            file_path: Path to the JSON model file.
            validate_config: If True, validates schema version, state/action metadata,
                discretization thresholds, and entry dimensions before loading.
            restore_hyperparameters: If True, restores learning_rate, discount_factor,
                epsilon, min_epsilon, epsilon_decay, and seed from the checkpoint.

        Raises:
            FileNotFoundError: If the specified model file does not exist.
            ValueError: If the file format is invalid or checkpoint metadata is incompatible.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Q-table model file not found: '{file_path}'")

        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if not isinstance(payload, dict) or "entries" not in payload or not isinstance(payload["entries"], list):
            raise ValueError(f"Invalid Q-table model file format in '{file_path}'. Missing 'entries'.")

        if validate_config:
            self._validate_checkpoint_payload(
                payload=payload,
                file_path=file_path,
                expected_feature_set=self.feature_set,
                expected_state_config=self.state_config,
            )

        if restore_hyperparameters and "hyperparameters" in payload:
            hp = payload["hyperparameters"]
            self.learning_rate = hp.get("learning_rate", self.learning_rate)
            self.discount_factor = hp.get("discount_factor", self.discount_factor)
            self.epsilon = hp.get("epsilon", self.epsilon)
            self.min_epsilon = hp.get("min_epsilon", self.min_epsilon)
            self.epsilon_decay = hp.get("epsilon_decay", self.epsilon_decay)
            if "seed" in hp:
                self.seed = hp["seed"]
                if self.seed is not None:
                    self.rng = random.Random(self.seed)

        self.q_table.clear()
        for entry in payload["entries"]:
            state = tuple(entry["state"])
            action = entry["action"]
            q_val = float(entry["q_value"])
            self.q_table[(state, action)] = q_val

    @classmethod
    def load_from_file(
        cls,
        file_path: Union[str, Path],
        validate_config: bool = True,
        feature_set: Optional[str] = None,
    ) -> "QLearningPlacementAgent":
        """Instantiates a new QLearningPlacementAgent directly from a saved JSON checkpoint.

        Args:
            file_path: Path to the JSON model file.
            validate_config: If True, enforces checkpoint schema and state compatibility.
            feature_set: Optional expected feature set for compatibility check.

        Returns:
            Configured QLearningPlacementAgent instance with loaded Q-table and hyperparameters.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Q-table model file not found: '{file_path}'")

        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if not isinstance(payload, dict) or "entries" not in payload:
            raise ValueError(f"Invalid Q-table model file format in '{file_path}'. Missing 'entries'.")

        saved_features = payload.get("feature_set", "cpu_ram")
        expected_fs = feature_set if feature_set is not None else saved_features

        sc = payload.get("state_config", {})
        state_cfg = StateDiscretizerConfig(
            vm_cpu_thresholds=tuple(sc.get("vm_cpu_thresholds", (2.0, 4.0))),
            vm_ram_thresholds=tuple(sc.get("vm_ram_thresholds", (4.0, 16.0))),
            vm_disk_thresholds=tuple(sc.get("vm_disk_thresholds", (1000.0, 10000.0))),
            host_cpu_thresholds=tuple(sc.get("host_cpu_thresholds", (0.40, 0.70))),
            host_ram_thresholds=tuple(sc.get("host_ram_thresholds", (0.40, 0.70))),
            host_disk_thresholds=tuple(sc.get("host_disk_thresholds", (0.40, 0.70))),
            host_temp_thresholds=tuple(sc.get("host_temp_thresholds", (55.0, 65.0, 75.0))),
            hotspot_threshold_c=float(sc.get("hotspot_threshold_c", 75.0)),
            warm_threshold_c=float(sc.get("warm_threshold_c", 65.0)),
        )

        if validate_config:
            cls._validate_checkpoint_payload(
                payload=payload,
                file_path=file_path,
                expected_feature_set=expected_fs,
                expected_state_config=state_cfg,
            )

        hp = payload.get("hyperparameters", {})
        agent = cls(
            learning_rate=hp.get("learning_rate", 0.1),
            discount_factor=hp.get("discount_factor", 0.95),
            epsilon=hp.get("epsilon", 1.0),
            min_epsilon=hp.get("min_epsilon", 0.05),
            epsilon_decay=hp.get("epsilon_decay", 0.995),
            seed=hp.get("seed", None),
            state_config=state_cfg,
            feature_set=saved_features,
        )

        agent.q_table.clear()
        for entry in payload.get("entries", []):
            state = tuple(entry["state"])
            action = entry["action"]
            q_val = float(entry["q_value"])
            agent.q_table[(state, action)] = q_val

        return agent
