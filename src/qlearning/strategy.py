"""Q-Learning simulator strategy for ThermoPlace — Phase 3 integration.

Integrates the tabular Q-Learning agent (Phase 1) and thermal reward function
(Phase 2) with the simulator's placement lifecycle hooks to deliver a complete
learning placement strategy that:

1. Records the pre-placement state for each VM at the moment of host selection.
2. Accumulates pending transitions within a time step (placement → outcome pairs).
3. After the thermal model is updated (``on_step_end``), computes rewards from
   the post-thermal datacenter state and writes Q-table updates.
4. Applies epsilon decay once per episode (simulation run), not once per step.

Training vs Evaluation Modes
-----------------------------
Training mode (``training=True``, default):
  - Epsilon-greedy exploration is active.
  - Q-table updates are written after every step.
  - Epsilon decays at the end of each episode (``on_simulation_end``).

Evaluation mode (``training=False``):
  - Epsilon is forced to 0.0 (pure greedy selection).
  - Q-table is read-only — no updates are written.
  - Existing learned Q-values are preserved exactly.

Usage
-----
Training::

    agent = QLearningPlacementAgent(seed=42)
    strategy = QLearningSimulatorStrategy(agent=agent, training=True)
    sim.run(schedule, strategy=strategy)

Evaluation::

    strategy.set_training(False)
    sim.run(eval_schedule, strategy=strategy)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.datacenter import DataCenter, Host
from src.placement.base import BasePlacementStrategy
from src.qlearning.agent import QLearningPlacementAgent
from src.qlearning.reward import RewardConfig, ThermalRewardCalculator
from src.workload import VM

logger = logging.getLogger(__name__)


@dataclass
class _PendingTransition:
    """Stores all data needed to compute a Q-table update after the thermal step."""
    vm: VM
    host: Optional[Host]
    placed: bool
    state: Tuple  # discretized state at the moment of host selection
    action: Optional[Any]  # host_id selected (or REJECT_ACTION if rejected)
    imbalance_before: float  # datacenter std(T) before placement
    hotspots_before: int  # count of hotspot hosts before placement
    reward: float = 0.0  # post-thermal immediate reward
    next_state: Optional[Any] = None  # per-action next states if known intra-step
    next_eligible_actions: Optional[List[Any]] = None
    host_temp_before: float = 25.0
    host_temps_before: List[float] = field(default_factory=list)
    host_index: int = -1
    was_host_idle: bool = False
    host_actual_cpu_before: float = 0.0


@dataclass
class QLearningTrainingStats:
    """Accumulates training statistics across episodes."""
    total_placements: int = 0
    total_rejections: int = 0
    total_q_updates: int = 0
    cumulative_reward: float = 0.0
    episode_count: int = 0
    epsilon_history: List[float] = field(default_factory=list)
    episode_rewards: List[float] = field(default_factory=list)


class QLearningSimulatorStrategy(BasePlacementStrategy):
    """Placement strategy that learns via tabular Q-Learning with thermal rewards.

    This class implements ``BasePlacementStrategy`` and uses the lifecycle hooks
    provided by ``Simulator`` to orchestrate the correct RL update sequence:

        [step_begin]
            → For each arriving VM:
                1. Record imbalance_before and hotspots_before.
                2. Select host (epsilon-greedy via agent).
                3. Allocate VM.
                4. Record pending transition.
            → [step_end] (after thermal model update)
                5. Compute reward from post-thermal observations.
                6. Build next state for next-VM lookahead.
                7. Write Q-table update (training mode only).
            → Repeat.
        [simulation_end]
            → Decay epsilon (once per episode).

    Args:
        agent: Configured ``QLearningPlacementAgent`` instance.
        reward_config: Optional ``RewardConfig`` overriding default reward weights.
        training: Whether to update the Q-table (True) or run greedy-only (False).
        name: Human-readable strategy name used in metrics output.
    """

    def __init__(
        self,
        agent: QLearningPlacementAgent,
        reward_config: Optional[RewardConfig] = None,
        training: bool = True,
        name: str = "Q-Learning",
    ) -> None:
        super().__init__(name=name)
        self.agent = agent
        self.reward_calculator = ThermalRewardCalculator(reward_config or RewardConfig())
        self.training = training
        self.feature_set = getattr(agent, "feature_set", "cpu_ram")
        self.stats = QLearningTrainingStats()
        self.current_episode_reward: float = 0.0
        self.last_episode_reward: float = 0.0

        if not training:
            self._eval_epsilon = self.agent.epsilon
            self.agent.epsilon = 0.0

        # Pending transitions buffered within a single time step
        self._pending: List[_PendingTransition] = []
        # Last transition of the prior time step awaiting s' from next VM or episode end
        self._deferred_transition: Optional[_PendingTransition] = None
        # Next-arriving VM lookahead (set by on_step_begin for the following step)
        self._next_vm: Optional[VM] = None
        # Cache all arriving VMs this step for lookahead calculation
        self._current_step_vms: List[VM] = []

    # ------------------------------------------------------------------
    # Public control API
    # ------------------------------------------------------------------

    def reset_episode(self) -> None:
        """Resets per-episode state while strictly preserving learned Q-values."""
        self._pending.clear()
        self._deferred_transition = None
        self._current_step_vms.clear()
        self.current_episode_reward = 0.0

    def set_training(self, training: bool) -> None:
        """Switch between training and evaluation mode at runtime.

        In evaluation mode epsilon is forced to 0.0 and the Q-table is frozen.
        """
        self.training = training
        if not training:
            if not hasattr(self, "_eval_epsilon"):
                self._eval_epsilon = self.agent.epsilon  # save so it can be restored
            self.agent.epsilon = 0.0
        else:
            self.restore_training()

    def restore_training(self) -> None:
        """Restore saved epsilon after a temporary evaluation run."""
        if hasattr(self, "_eval_epsilon"):
            self.agent.epsilon = self._eval_epsilon

    def _apply_q_update(
        self,
        trans: _PendingTransition,
        next_state: Optional[Any],
        terminal: bool,
        next_eligible_actions: Optional[List[Any]],
    ) -> None:
        """Applies one Bellman Q-table update if training is enabled."""
        if not self.training or not trans.state or trans.action is None:
            return
        self.agent.update(
            state=trans.state,
            action=trans.action,
            reward=trans.reward,
            next_state=next_state,
            terminal=terminal,
            next_eligible_actions=next_eligible_actions,
        )
        self.stats.total_q_updates += 1

    # ------------------------------------------------------------------
    # BasePlacementStrategy — required abstract method
    # ------------------------------------------------------------------

    def select_host(self, vm: VM, datacenter: DataCenter) -> Optional[Host]:
        """Selects a host using epsilon-greedy policy.

        Records the pre-placement state and eligible hosts for later Q-update.
        Finalizes any deferred transition from the previous step using the current
        updated datacenter state as s', then defers the current transition until
        the subsequent decision or episode end.

        Args:
            vm: VM requesting placement.
            datacenter: Current datacenter state.

        Returns:
            Selected Host (or None if no eligible host exists).
        """
        eligible_hosts = self.agent.get_eligible_hosts(vm, datacenter)
        if eligible_hosts:
            current_next_state = {
                h.host_id: self.agent.discretize_state(vm, h, datacenter)
                for h in eligible_hosts
            }
            current_next_actions = [h.host_id for h in eligible_hosts]
        else:
            rej_state = self.agent.discretize_rejection_state(vm, datacenter)
            current_next_state = {self.agent.REJECT_ACTION: rej_state}
            current_next_actions = [self.agent.REJECT_ACTION]

        # Complete the prior step's deferred transition now that the environment
        # (resources + thermal + releases) has updated to the next decision state.
        if self._deferred_transition is not None:
            self._apply_q_update(
                self._deferred_transition,
                next_state=current_next_state,
                terminal=False,
                next_eligible_actions=current_next_actions,
            )
            self._deferred_transition = None

        # Link prior intra-step VM decision (if any) to this post-allocation state.
        if self._pending:
            self._pending[-1].next_state = current_next_state
            self._pending[-1].next_eligible_actions = current_next_actions

        # Snapshot imbalance and hotspot count BEFORE placement
        host_temps_before = [h.simulated_temperature_c for h in datacenter.hosts]
        imbalance_before = float(np.std(host_temps_before)) if len(host_temps_before) > 1 else 0.0
        hotspots_before = sum(
            1 for t in host_temps_before
            if t >= self.reward_calculator.config.hotspot_threshold_c
        )

        if not eligible_hosts:
            # Record a rejection transition so rejection penalties are learned
            self._pending.append(_PendingTransition(
                vm=vm,
                host=None,
                placed=False,
                state=current_next_state[self.agent.REJECT_ACTION],
                action=self.agent.REJECT_ACTION,
                imbalance_before=imbalance_before,
                hotspots_before=hotspots_before,
            ))
            self.stats.total_rejections += 1
            return None

        selected_host = self.agent.select_host(vm, datacenter)
        if selected_host is None:
            # Fallback: exploration chose None (should not happen, but guard)
            selected_host = eligible_hosts[0]

        pre_state = current_next_state.get(selected_host.host_id)
        if pre_state is None:
            pre_state = self.agent.discretize_state(vm, selected_host, datacenter)

        host_index = next(
            (idx for idx, h in enumerate(datacenter.hosts) if h.host_id == selected_host.host_id),
            -1,
        )

        self._pending.append(_PendingTransition(
            vm=vm,
            host=selected_host,
            placed=False,  # will be updated in on_placement_outcome
            state=pre_state,
            action=selected_host.host_id,
            imbalance_before=imbalance_before,
            hotspots_before=hotspots_before,
            host_temp_before=float(selected_host.simulated_temperature_c),
            host_temps_before=list(host_temps_before),
            host_index=host_index,
            was_host_idle=(len(selected_host.allocated_vms) == 0),
            host_actual_cpu_before=float(selected_host.actual_used_cpu),
        ))

        return selected_host

    # ------------------------------------------------------------------
    # Lifecycle hooks
    # ------------------------------------------------------------------

    def on_step_begin(
        self,
        time_step: int,
        arriving_vms: List[VM],
        datacenter: DataCenter,
    ) -> None:
        """Cache VMs arriving this step and initialize step buffers."""
        if time_step == 0:
            self.current_episode_reward = 0.0
            self._deferred_transition = None
        self._current_step_vms = list(arriving_vms)
        self._pending.clear()

    def on_placement_outcome(
        self,
        vm: VM,
        host: Optional[Host],
        placed: bool,
        time_step: int,
        datacenter: DataCenter,
    ) -> None:
        """Update the placed flag on the most recent pending transition."""
        # Match by VM identity — the last _pending entry for this vm
        for trans in reversed(self._pending):
            if trans.vm is vm:
                trans.placed = placed
                if not placed:
                    if trans.host is not None:
                        self.stats.total_rejections += 1
                    trans.host = None
                break

    def on_step_end(
        self,
        time_step: int,
        datacenter: DataCenter,
        thermal_model: Any = None,
    ) -> None:
        """Compute rewards and perform sequential Q-table updates after the thermal update.

        Called by the simulator after ``thermal_model.update_datacenter()`` so
        that reward components based on post-placement temperatures are accurate.
        """
        if not self._pending:
            return

        # Snapshot post-thermal state per placed host for isolated attribution
        hotspot_thresh = self.reward_calculator.config.hotspot_threshold_c
        include_disk = (self.feature_set != "cpu_ram")

        # Precompute per-host totals when multiple VMs in the same step land on one host
        same_host_groups: Dict[str, List[_PendingTransition]] = {}
        for trans in self._pending:
            if trans.placed and trans.host is not None:
                same_host_groups.setdefault(trans.host.host_id, []).append(trans)

        for trans in self._pending:
            if trans.placed and trans.host is not None:
                host = trans.host
                host_temp_after = float(host.simulated_temperature_c)
                host_util = float(host.cpu_utilization)
                host_ram_util = float(host.ram_utilization)
                if self.feature_set == "cpu_ram_disk_read":
                    host_disk_util = float(host.disk_read_utilization)
                elif self.feature_set == "cpu_ram_disk_write":
                    host_disk_util = float(host.disk_write_utilization)
                else:
                    host_disk_util = float(host.disk_io_utilization)

                # Isolate this placement's host hotspot transition (avoid blaming unrelated hosts)
                is_new_hotspot = (trans.host_temp_before < hotspot_thresh) and (host_temp_after >= hotspot_thresh)
                is_existing_hotspot = (trans.host_temp_before >= hotspot_thresh) and (host_temp_after >= hotspot_thresh)

                # Isolate this placement's thermal imbalance impact using counterfactual DC temps
                if trans.host_temps_before and 0 <= trans.host_index < len(trans.host_temps_before):
                    counterfactual_temps = list(trans.host_temps_before)
                    counterfactual_temps[trans.host_index] = host_temp_after
                    isolated_imb_after = (
                        float(np.std(counterfactual_temps)) if len(counterfactual_temps) > 1 else 0.0
                    )
                else:
                    host_temps_after = [h.simulated_temperature_c for h in datacenter.hosts]
                    isolated_imb_after = (
                        float(np.std(host_temps_after)) if len(host_temps_after) > 1 else 0.0
                    )

                # Proportional attribution if multiple VMs in this step landed on the exact same host
                group = same_host_groups.get(host.host_id, [trans])
                if len(group) > 1:
                    total_group_cpu = sum(max(0.0, float(p.vm.current_actual_cpu)) for p in group)
                    if total_group_cpu > 0.0:
                        share = max(0.0, float(trans.vm.current_actual_cpu)) / total_group_cpu
                    else:
                        share = 1.0 / len(group)
                    attributed_temp_before = host_temp_after - share * (host_temp_after - trans.host_temp_before)
                    attributed_imb_after = trans.imbalance_before + share * (
                        isolated_imb_after - trans.imbalance_before
                    )
                    is_first_on_host = (group[0] is trans)
                    attributed_was_idle = bool(trans.was_host_idle and is_first_on_host)
                else:
                    share = 1.0
                    attributed_temp_before = trans.host_temp_before
                    attributed_imb_after = isolated_imb_after
                    attributed_was_idle = trans.was_host_idle

                # Compute placement power impact consistently with ThermalModel
                if thermal_model is not None and hasattr(thermal_model, "estimate_host_power_w"):
                    power_after_w = float(thermal_model.estimate_host_power_w(host))
                else:
                    power_after_w = float(
                        host.idle_power_w
                        + (host.max_power_w - host.idle_power_w) * host.actual_cpu_utilization
                    )
                u_before = min(1.0, max(0.0, trans.host_actual_cpu_before / max(1, host.total_cpu)))
                power_before_w = float(host.idle_power_w + (host.max_power_w - host.idle_power_w) * u_before)
                if len(group) > 1 and not attributed_was_idle:
                    power_after_w = power_before_w + share * max(0.0, power_after_w - power_before_w)

                breakdown = self.reward_calculator.compute_reward(
                    placement_success=True,
                    host_temp_c=host_temp_after,
                    host_util=host_util,
                    is_new_hotspot=is_new_hotspot,
                    is_existing_hotspot=is_existing_hotspot,
                    imbalance_before=trans.imbalance_before,
                    imbalance_after=attributed_imb_after,
                    host_disk_util=host_disk_util,
                    host_ram_util=host_ram_util,
                    include_disk_in_balance=include_disk,
                    host_temp_before_c=attributed_temp_before,
                    host_power_w=power_after_w,
                    host_power_before_w=power_before_w,
                    host_max_power_w=float(host.max_power_w),
                    was_host_idle=attributed_was_idle,
                )
                reward = breakdown.total_reward
                self.stats.total_placements += 1

            else:
                # Rejection reward
                breakdown = self.reward_calculator.compute_reward(placement_success=False)
                reward = breakdown.total_reward

            trans.reward = reward
            self.stats.cumulative_reward += reward
            self.current_episode_reward += reward

            if self.training and trans.state and trans.action is not None:
                if trans.next_state is not None:
                    self._apply_q_update(
                        trans,
                        next_state=trans.next_state,
                        terminal=False,
                        next_eligible_actions=trans.next_eligible_actions,
                    )
                else:
                    # Wait for the next arriving VM (for non-terminal s') or episode end (terminal)
                    self._deferred_transition = trans

        self._pending.clear()

    def on_simulation_end(self, datacenter: DataCenter) -> None:
        """Finalize the final VM decision as terminal and decay epsilon."""
        if self._deferred_transition is not None:
            self._apply_q_update(
                self._deferred_transition,
                next_state=None,
                terminal=True,
                next_eligible_actions=None,
            )
            self._deferred_transition = None

        self.stats.episode_count += 1
        self.last_episode_reward = self.current_episode_reward
        self.stats.episode_rewards.append(self.last_episode_reward)
        if self.training:
            new_eps = self.agent.decay_epsilon()
            self.stats.epsilon_history.append(new_eps)
            logger.info(
                "Episode %d complete | cumulative_reward=%.2f | episode_reward=%.2f | epsilon=%.4f",
                self.stats.episode_count,
                self.stats.cumulative_reward,
                self.last_episode_reward,
                new_eps,
            )

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def epsilon(self) -> float:
        """Current exploration rate."""
        return self.agent.epsilon

    @property
    def q_table_size(self) -> int:
        """Number of non-zero entries in the Q-table."""
        return len(self.agent.q_table)

