"""Unit tests for Tabular Q-Learning placement agent."""

import unittest
from src.datacenter import DataCenter, Host
from src.qlearning.agent import QLearningPlacementAgent, StateDiscretizerConfig
from src.qlearning.reward import RewardConfig
from src.qlearning.strategy import QLearningSimulatorStrategy
from src.simulator import Simulator
from src.thermal import ThermalConfig, ThermalModel
from src.workload import VM


class TestQLearningAgent(unittest.TestCase):
    def setUp(self):
        self.dc = DataCenter.create_standard_datacenter(
            num_racks=1,
            hosts_per_rack=3,
            cpu_per_host=8,
            ram_per_host=16,
            initial_temperature_c=25.0,
        )
        self.agent = QLearningPlacementAgent(
            learning_rate=0.1,
            discount_factor=0.95,
            epsilon=1.0,
            min_epsilon=0.05,
            epsilon_decay=0.995,
            seed=42,
        )

    # -------------------------------------------------------------------------
    # 1. State Discretization Tests
    # -------------------------------------------------------------------------

    def test_state_discretization_categories(self):
        """Verifies state discretization accurately partitions continuous metrics into bins."""
        # Test VM CPU tiers: small (<=2), medium (3-4), large (>4)
        s_small_cpu = self.agent.discretize_state(vm_cpu=2, vm_ram=4, host_cpu=0.1, host_ram=0.1, host_temp=40.0)
        s_med_cpu = self.agent.discretize_state(vm_cpu=4, vm_ram=4, host_cpu=0.1, host_ram=0.1, host_temp=40.0)
        s_lrg_cpu = self.agent.discretize_state(vm_cpu=8, vm_ram=4, host_cpu=0.1, host_ram=0.1, host_temp=40.0)
        self.assertEqual(s_small_cpu[0], "SMALL")
        self.assertEqual(s_med_cpu[0], "MEDIUM")
        self.assertEqual(s_lrg_cpu[0], "LARGE")

        # Test VM RAM tiers: small (<=4), medium (5-16), large (>16)
        s_small_ram = self.agent.discretize_state(vm_cpu=2, vm_ram=4, host_cpu=0.1, host_ram=0.1, host_temp=40.0)
        s_med_ram = self.agent.discretize_state(vm_cpu=2, vm_ram=16, host_cpu=0.1, host_ram=0.1, host_temp=40.0)
        s_lrg_ram = self.agent.discretize_state(vm_cpu=2, vm_ram=32, host_cpu=0.1, host_ram=0.1, host_temp=40.0)
        self.assertEqual(s_small_ram[1], "SMALL")
        self.assertEqual(s_med_ram[1], "MEDIUM")
        self.assertEqual(s_lrg_ram[1], "LARGE")

        # Test Host CPU utilization: low (<0.35), medium (0.35-0.70), high (>=0.70)
        s_low_u = self.agent.discretize_state(vm_cpu=2, vm_ram=4, host_cpu=0.20, host_ram=0.1, host_temp=40.0)
        s_med_u = self.agent.discretize_state(vm_cpu=2, vm_ram=4, host_cpu=0.50, host_ram=0.1, host_temp=40.0)
        s_high_u = self.agent.discretize_state(vm_cpu=2, vm_ram=4, host_cpu=0.85, host_ram=0.1, host_temp=40.0)
        self.assertEqual(s_low_u[2], "LOW")
        self.assertEqual(s_med_u[2], "MEDIUM")
        self.assertEqual(s_high_u[2], "HIGH")

        # Test Host RAM utilization
        s_low_ram = self.agent.discretize_state(vm_cpu=2, vm_ram=4, host_cpu=0.1, host_ram=0.20, host_temp=40.0)
        s_med_ram = self.agent.discretize_state(vm_cpu=2, vm_ram=4, host_cpu=0.1, host_ram=0.60, host_temp=40.0)
        s_high_ram = self.agent.discretize_state(vm_cpu=2, vm_ram=4, host_cpu=0.1, host_ram=0.90, host_temp=40.0)
        self.assertEqual(s_low_ram[3], "LOW")
        self.assertEqual(s_med_ram[3], "MEDIUM")
        self.assertEqual(s_high_ram[3], "HIGH")

        # Test Host temperature: cool (<55°C), normal (55-65°C), warm (65-75°C), hot (>=75°C)
        s_cool_t = self.agent.discretize_state(vm_cpu=2, vm_ram=4, host_cpu=0.1, host_ram=0.1, host_temp=45.0)
        s_norm_t = self.agent.discretize_state(vm_cpu=2, vm_ram=4, host_cpu=0.1, host_ram=0.1, host_temp=60.0)
        s_warm_t = self.agent.discretize_state(vm_cpu=2, vm_ram=4, host_cpu=0.1, host_ram=0.1, host_temp=70.0)
        s_hot_t = self.agent.discretize_state(vm_cpu=2, vm_ram=4, host_cpu=0.1, host_ram=0.1, host_temp=76.0)
        self.assertEqual(s_cool_t[4], "COOL")
        self.assertEqual(s_norm_t[4], "NORMAL")
        self.assertEqual(s_warm_t[4], "WARM")
        self.assertEqual(s_hot_t[4], "HOT")

    def test_state_discretization_with_entities(self):
        """Verifies state discretization works seamlessly when passed VM, Host, and DataCenter objects."""
        vm = VM(vm_id=1, cpu_demand=4, ram_demand=8, arrival_time=0)
        host = self.dc.hosts[0]
        host.used_cpu = 4
        host.used_ram = 8
        host.simulated_temperature_c = 60.0

        state = self.agent.discretize_state(vm, host, self.dc)
        self.assertIsInstance(state, tuple)
        self.assertEqual(len(state), 6)
        self.assertEqual(state[0], "MEDIUM")  # 4 cores
        self.assertEqual(state[1], "MEDIUM")  # 8 GB
        self.assertEqual(state[2], "MEDIUM")  # 4/8 = 50%
        self.assertEqual(state[3], "MEDIUM")  # 8/16 = 50%
        self.assertEqual(state[4], "NORMAL")  # 60.0°C
        self.assertIn(state[5], ["COOL", "MODERATE", "CRITICAL"])

    def test_datacenter_thermal_condition_hotspot_detection(self):
        """Discretization identifies overall datacenter thermal criticality when a host reaches hotspot."""
        vm = VM(vm_id=1, cpu_demand=2, ram_demand=4, arrival_time=0)
        host0 = self.dc.hosts[0]

        # Normal datacenter state
        state_normal = self.agent.discretize_state(vm, host0, self.dc)
        self.assertNotEqual(state_normal[5], "CRITICAL")

        # Induce hotspot on another host (e.g. 78°C >= 75°C)
        self.dc.hosts[2].simulated_temperature_c = 78.0
        state_critical = self.agent.discretize_state(vm, host0, self.dc)
        self.assertEqual(state_critical[5], "CRITICAL")

    # -------------------------------------------------------------------------
    # 2. Eligible-Host Identification Tests
    # -------------------------------------------------------------------------

    def test_eligible_hosts_capacity_filtering(self):
        """Correctly excludes hosts that violate CPU or RAM capacity constraints."""
        # Host 0: 6/8 CPU used (only 2 left), 4/16 RAM used (12 left)
        self.dc.hosts[0].used_cpu = 6
        self.dc.hosts[0].used_ram = 4

        # Host 1: 2/8 CPU used (6 left), 14/16 RAM used (only 2 left)
        self.dc.hosts[1].used_cpu = 2
        self.dc.hosts[1].used_ram = 14

        # Host 2: 0/8 CPU used (8 left), 0/16 RAM used (16 left) -> fully capable
        self.dc.hosts[2].used_cpu = 0
        self.dc.hosts[2].used_ram = 0

        # VM requiring 4 CPU and 4 RAM:
        # Host 0 fails on CPU (needs 4, only 2 left)
        # Host 1 fails on RAM (needs 4, only 2 left)
        # Host 2 satisfies both
        vm = VM(vm_id=1, cpu_demand=4, ram_demand=4, arrival_time=0)
        eligible = self.agent.get_eligible_hosts(vm, self.dc)

        self.assertEqual(len(eligible), 1)
        self.assertEqual(eligible[0].host_id, "R0_H2")

    # -------------------------------------------------------------------------
    # 3. Action Selection & Ineligible Host Exclusion Tests
    # -------------------------------------------------------------------------

    def test_agent_never_selects_ineligible_host_under_exploration(self):
        """Under 100% exploration (epsilon=1.0), agent must still never pick an ineligible host."""
        self.agent.epsilon = 1.0

        # Saturate Host 0 and Host 1 completely
        self.dc.hosts[0].used_cpu = 8
        self.dc.hosts[0].used_ram = 16
        self.dc.hosts[1].used_cpu = 8
        self.dc.hosts[1].used_ram = 16

        # Only Host 2 has capacity
        self.dc.hosts[2].used_cpu = 0
        self.dc.hosts[2].used_ram = 0

        vm = VM(vm_id=1, cpu_demand=2, ram_demand=4, arrival_time=0)

        # In 50 exploratory selections, it must ALWAYS select Host 2
        for _ in range(50):
            selected = self.agent.select_host(vm, self.dc)
            self.assertIsNotNone(selected)
            self.assertEqual(selected.host_id, "R0_H2")

    def test_no_eligible_host_returns_rejection(self):
        """When all hosts are saturated or incapable, agent returns None (rejection)."""
        # Saturate all hosts
        for host in self.dc.hosts:
            host.used_cpu = 8
            host.used_ram = 16

        vm = VM(vm_id=99, cpu_demand=2, ram_demand=4, arrival_time=0)
        self.assertEqual(self.agent.get_eligible_hosts(vm, self.dc), [])

        # Both greedy and exploratory modes must return None
        self.agent.epsilon = 0.0
        self.assertIsNone(self.agent.select_host(vm, self.dc))

        self.agent.epsilon = 1.0
        self.assertIsNone(self.agent.select_host(vm, self.dc))

        # Direct select_action on empty eligible list
        self.assertIsNone(self.agent.select_action("state", []))

    def test_exploration_selects_among_eligible_hosts(self):
        """Under exploration, choices cover all eligible hosts without picking ineligible ones."""
        self.agent.epsilon = 1.0
        # Host 0 and Host 1 are eligible, Host 2 is saturated
        self.dc.hosts[2].used_cpu = 8
        self.dc.hosts[2].used_ram = 16

        vm = VM(vm_id=1, cpu_demand=2, ram_demand=4, arrival_time=0)
        counts = {"R0_H0": 0, "R0_H1": 0, "R0_H2": 0}

        for _ in range(100):
            selected = self.agent.select_host(vm, self.dc)
            counts[selected.host_id] += 1

        self.assertGreater(counts["R0_H0"], 0)
        self.assertGreater(counts["R0_H1"], 0)
        self.assertEqual(counts["R0_H2"], 0)  # Ineligible host is never selected

    def test_greedy_selection_chooses_highest_q_value(self):
        """Under exploitation (epsilon=0.0), agent selects the eligible host with highest Q-value."""
        self.agent.epsilon = 0.0
        vm = VM(vm_id=1, cpu_demand=2, ram_demand=4, arrival_time=0)

        # All 3 hosts eligible
        state_h0 = self.agent.discretize_state(vm, self.dc.hosts[0], self.dc)
        state_h1 = self.agent.discretize_state(vm, self.dc.hosts[1], self.dc)
        state_h2 = self.agent.discretize_state(vm, self.dc.hosts[2], self.dc)

        # Bias Q-value for Host 1
        self.agent.set_q_value(state_h0, "R0_H0", 1.0)
        self.agent.set_q_value(state_h1, "R0_H1", 10.0)
        self.agent.set_q_value(state_h2, "R0_H2", 3.0)

        selected = self.agent.select_host(vm, self.dc)
        self.assertEqual(selected.host_id, "R0_H1")

        # Now bias Host 2 higher
        self.agent.set_q_value(state_h2, "R0_H2", 25.0)
        selected_updated = self.agent.select_host(vm, self.dc)
        self.assertEqual(selected_updated.host_id, "R0_H2")

    def test_select_action_standalone(self):
        """select_action functions standalone with explicit state and eligible actions list."""
        self.agent.epsilon = 0.0
        state = ("SMALL", "SMALL", "LOW", "LOW", "COOL", "NORMAL")
        actions = ["H0", "H1", "H2"]

        self.agent.set_q_value(state, "H0", -1.0)
        self.agent.set_q_value(state, "H1", 5.5)
        self.agent.set_q_value(state, "H2", 2.0)

        chosen = self.agent.select_action(state, actions)
        self.assertEqual(chosen, "H1")

    # -------------------------------------------------------------------------
    # 4. Q-Learning Update & Bellman Equation Tests
    # -------------------------------------------------------------------------

    def test_q_learning_exact_benchmark_update(self):
        """Validates specific mathematical update: Q=0, alpha=0.1, gamma=0.9, r=10, max_Q'=5 -> Q=1.45."""
        agent = QLearningPlacementAgent(learning_rate=0.1, discount_factor=0.9)
        s = "state_benchmark"
        a = "host_action"
        s_next = "state_next_benchmark"

        # Current Q-value = 0 (unseen state-action pair)
        self.assertEqual(agent.get_q_value(s, a), 0.0)

        # Maximum next-state Q-value = 5
        agent.set_q_value(s_next, "action_1", 2.0)
        agent.set_q_value(s_next, "action_2", 5.0)  # max Q(s', a') = 5.0
        agent.set_q_value(s_next, "action_3", 1.0)

        # Target = 10 + 0.9 * 5 = 14.5
        # Expected new Q = 0 + 0.1 * (14.5 - 0) = 1.45
        updated_q = agent.update(
            state=s,
            action=a,
            reward=10.0,
            next_state=s_next,
            terminal=False,
            next_eligible_actions=["action_1", "action_2", "action_3"],
        )

        self.assertAlmostEqual(updated_q, 1.45, places=5)
        self.assertAlmostEqual(agent.get_q_value(s, a), 1.45, places=5)

    def test_q_learning_update_mathematical_formula(self):
        """Verifies Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]."""
        self.agent.learning_rate = 0.1
        self.agent.discount_factor = 0.95

        s = "state_current"
        a = "action_host_1"
        s_prime = "state_next"

        # Initialize Q-values for next state actions
        self.agent.set_q_value(s_prime, "action_a", 4.0)
        self.agent.set_q_value(s_prime, "action_b", 8.0)  # max Q(s', a') = 8.0
        self.agent.set_q_value(s_prime, "action_c", 2.0)

        # Initial Q(s, a) = 0.0
        self.assertEqual(self.agent.get_q_value(s, a), 0.0)

        # Transition: reward = 10.0, non-terminal
        # Expected Target = 10.0 + 0.95 * 8.0 = 10.0 + 7.6 = 17.6
        # Expected new Q = 0.0 + 0.1 * (17.6 - 0.0) = 1.76
        new_q = self.agent.update(
            state=s,
            action=a,
            reward=10.0,
            next_state=s_prime,
            terminal=False,
            next_eligible_actions=["action_a", "action_b", "action_c"],
        )

        self.assertAlmostEqual(new_q, 1.76, places=5)
        self.assertAlmostEqual(self.agent.get_q_value(s, a), 1.76, places=5)

        # Second update from current state Q = 1.76
        # reward = -2.0, next actions max = 8.0
        # Expected Target = -2.0 + 0.95 * 8.0 = 5.6
        # Expected new Q = 1.76 + 0.1 * (5.6 - 1.76) = 1.76 + 0.1 * 3.84 = 2.144
        new_q_2 = self.agent.update(
            state=s,
            action=a,
            reward=-2.0,
            next_state=s_prime,
            terminal=False,
            next_eligible_actions=["action_a", "action_b", "action_c"],
        )
        self.assertAlmostEqual(new_q_2, 2.144, places=5)
        self.assertAlmostEqual(self.agent.get_q_value(s, a), 2.144, places=5)

    def test_terminal_transition_omits_future_q(self):
        """Terminal transitions must not include the gamma * max Q(s', a') future term."""
        self.agent.learning_rate = 0.1
        self.agent.discount_factor = 0.95

        s = "state_current"
        a = "action_host_1"
        s_prime = "state_next"

        # Even if next state has high Q-values
        self.agent.set_q_value(s_prime, "action_a", 100.0)

        # Initial Q(s, a) = 5.0
        self.agent.set_q_value(s, a, 5.0)

        # Terminal update with reward = 20.0
        # Expected Target = 20.0 (no future Q term!)
        # Expected new Q = 5.0 + 0.1 * (20.0 - 5.0) = 5.0 + 1.5 = 6.5
        new_q = self.agent.update(
            state=s,
            action=a,
            reward=20.0,
            next_state=s_prime,
            terminal=True,
            next_eligible_actions=["action_a"],
        )

        self.assertAlmostEqual(new_q, 6.5, places=5)
        self.assertAlmostEqual(self.agent.get_q_value(s, a), 6.5, places=5)

        # Also verify train_step alias with done=True
        new_q_ts = self.agent.train_step(
            state=s,
            action=a,
            reward=0.0,
            next_state=s_prime,
            done=True,
        )
        # Expected new Q = 6.5 + 0.1 * (0.0 - 6.5) = 5.85
        self.assertAlmostEqual(new_q_ts, 5.85, places=5)

    # -------------------------------------------------------------------------
    # 5. Exploration Decay Tests
    # -------------------------------------------------------------------------

    def test_epsilon_decay_and_minimum_bound(self):
        """Epsilon decays multiplicatively but never drops below min_epsilon."""
        agent = QLearningPlacementAgent(
            epsilon=1.0,
            min_epsilon=0.05,
            epsilon_decay=0.5,  # rapid decay for test
        )

        # Step 1: 1.0 * 0.5 = 0.5
        e1 = agent.decay_epsilon()
        self.assertAlmostEqual(e1, 0.5)

        # Step 2: 0.5 * 0.5 = 0.25
        e2 = agent.decay_epsilon()
        self.assertAlmostEqual(e2, 0.25)

        # Step 3: 0.25 * 0.5 = 0.125
        e3 = agent.decay_epsilon()
        self.assertAlmostEqual(e3, 0.125)

        # Step 4: 0.125 * 0.5 = 0.0625
        e4 = agent.decay_epsilon()
        self.assertAlmostEqual(e4, 0.0625)

        # Step 5: 0.0625 * 0.5 = 0.03125 -> capped at min_epsilon (0.05)
        e5 = agent.decay_epsilon()
        self.assertAlmostEqual(e5, 0.05)

        # Step 6: stays at min_epsilon
        e6 = agent.decay_epsilon()
        self.assertAlmostEqual(e6, 0.05)
        self.assertEqual(agent.epsilon, 0.05)

    # -------------------------------------------------------------------------
    # 6. Reproducibility & Sparse Q-Table Tests
    # -------------------------------------------------------------------------

    def test_random_seed_reproducibility(self):
        """Agents with identical seeds generate an identical sequence of exploration choices."""
        agent1 = QLearningPlacementAgent(epsilon=0.5, seed=12345)
        agent2 = QLearningPlacementAgent(epsilon=0.5, seed=12345)
        agent3 = QLearningPlacementAgent(epsilon=0.5, seed=99999)

        vm = VM(vm_id=1, cpu_demand=2, ram_demand=4, arrival_time=0)

        choices1 = [agent1.select_host(vm, self.dc).host_id for _ in range(50)]
        choices2 = [agent2.select_host(vm, self.dc).host_id for _ in range(50)]
        choices3 = [agent3.select_host(vm, self.dc).host_id for _ in range(50)]

        # Agent 1 and Agent 2 must match exactly at every step
        self.assertEqual(choices1, choices2)
        # Agent 3 with different seed must diverge
        self.assertNotEqual(choices1, choices3)

    def test_q_table_sparse_initialization_and_reset(self):
        """Unseen pairs return 0.0 without manual pre-allocation; reset clears table."""
        s = ("SMALL", "SMALL", "LOW", "LOW", "COOL", "NORMAL")
        self.assertEqual(self.agent.get_q_value(s, "R0_H0"), 0.0)
        self.assertEqual(self.agent.q_table[(s, "R0_H0")], 0.0)

        self.agent.set_q_value(s, "R0_H0", 4.2)
        self.assertEqual(self.agent.get_q_value(s, "R0_H0"), 4.2)
        self.assertEqual(self.agent.q_table[(s, "R0_H0")], 4.2)

        self.agent.reset_q_table()
        self.assertEqual(len(self.agent.q_table), 0)
        self.assertEqual(self.agent.get_q_value(s, "R0_H0"), 0.0)


class TestSequentialQLearning(unittest.TestCase):
    """Deterministic unit tests for sequential RL transitions, Bellman updates,
    rejection propagation, valid next-action filtering, and terminal handling.
    """

    @staticmethod
    def _simple_reward_config(w_success: float = 10.0, w_reject: float = 10.0) -> RewardConfig:
        """Creates a reward config with zeroed shaping terms for exact Q verification."""
        return RewardConfig(
            w_success=w_success,
            w_util=0.0,
            w_resource_balance=0.0,
            w_overload=0.0,
            w_energy=0.0,
            w_temp=0.0,
            w_temp_delta=0.0,
            w_new_hotspot=0.0,
            w_hotspot_active=0.0,
            w_imbalance=0.0,
            w_disk_penalty=0.0,
            w_reject=w_reject,
        )

    def test_sequential_state_transitions_and_bellman_update(self):
        """Sequential VMs across steps update s' from post-placement DC and bootstrap future Q."""
        dc = DataCenter.create_standard_datacenter(
            num_racks=1, hosts_per_rack=2, cpu_per_host=8, ram_per_host=16, initial_temperature_c=25.0
        )
        agent = QLearningPlacementAgent(
            learning_rate=0.5, discount_factor=0.8, epsilon=0.0, seed=0
        )
        strategy = QLearningSimulatorStrategy(
            agent=agent, reward_config=self._simple_reward_config(), training=True
        )
        sim = Simulator(datacenter=dc, thermal_model=ThermalModel(ThermalConfig()))

        vm0 = VM(vm_id="v0", cpu_demand=4, ram_demand=8, arrival_time=0, duration=10)
        vm1 = VM(vm_id="v1", cpu_demand=4, ram_demand=8, arrival_time=1, duration=10)

        # Initial pre-placement state for both empty hosts
        s0 = agent.discretize_state(vm0, dc.hosts[0], dc)
        self.assertEqual(s0, ("MEDIUM", "MEDIUM", "LOW", "LOW", "COOL", "COOL"))

        # Bias greedy selection cleanly: vm0 -> R0_H0 (Q=2.0), then vm1 sees R0_H0=MEDIUM (Q=0.0) vs R0_H1=LOW (Q=1.0)
        agent.set_q_value(s0, "R0_H0", 2.0)
        agent.set_q_value(s0, "R0_H1", 1.0)

        sim.run({0: [vm0], 1: [vm1]}, strategy=strategy, total_steps=3)

        # Transition 0 (non-terminal):
        # At t=1, R0_H0 is MEDIUM/MEDIUM (Q=0.0), R0_H1 is LOW/LOW (= s0, Q=1.0).
        # max Q(s', a') = max(0.0, 1.0) = 1.0.
        # Q(s0, R0_H0) = 2.0 + 0.5 * [10.0 + 0.8 * 1.0 - 2.0] = 6.4
        self.assertAlmostEqual(agent.get_q_value(s0, "R0_H0"), 6.4, places=6)

        # Transition 1 (final decision in episode -> terminal, future Q = 0.0):
        # Q(s0, R0_H1) = 1.0 + 0.5 * [10.0 - 1.0] = 5.5
        self.assertAlmostEqual(agent.get_q_value(s0, "R0_H1"), 5.5, places=6)
        self.assertEqual(strategy.stats.total_q_updates, 2)
        self.assertEqual(strategy.stats.total_placements, 2)

    def test_intra_step_sequential_transitions(self):
        """Multiple VMs arriving in the same step transition sequentially using updated allocations."""
        dc = DataCenter.create_standard_datacenter(
            num_racks=1, hosts_per_rack=2, cpu_per_host=8, ram_per_host=16, initial_temperature_c=25.0
        )
        agent = QLearningPlacementAgent(
            learning_rate=0.5, discount_factor=0.8, epsilon=0.0, seed=0
        )
        strategy = QLearningSimulatorStrategy(
            agent=agent, reward_config=self._simple_reward_config(), training=True
        )
        sim = Simulator(datacenter=dc, thermal_model=ThermalModel(ThermalConfig()))

        vm0 = VM(vm_id="v0", cpu_demand=4, ram_demand=8, arrival_time=0, duration=10)
        vm1 = VM(vm_id="v1", cpu_demand=4, ram_demand=8, arrival_time=0, duration=10)
        s0 = agent.discretize_state(vm0, dc.hosts[0], dc)
        agent.set_q_value(s0, "R0_H0", 2.0)
        agent.set_q_value(s0, "R0_H1", 1.0)

        sim.run({0: [vm0, vm1]}, strategy=strategy, total_steps=2)

        # Identical Bellman math: vm0 -> R0_H0 (non-terminal -> 6.4), vm1 -> R0_H1 (terminal -> 5.5)
        self.assertAlmostEqual(agent.get_q_value(s0, "R0_H0"), 6.4, places=6)
        self.assertAlmostEqual(agent.get_q_value(s0, "R0_H1"), 5.5, places=6)
        self.assertEqual(strategy.stats.total_q_updates, 2)

    def test_future_q_value_per_host_dict_excludes_ineligible_actions(self):
        """Per-host next_state dict evaluates each valid host's own state and ignores ineligible hosts."""
        agent = QLearningPlacementAgent(learning_rate=0.5, discount_factor=0.8, epsilon=0.0)
        s_curr = ("SMALL", "SMALL", "LOW", "LOW", "COOL", "COOL")
        s_h0 = ("MEDIUM", "MEDIUM", "MEDIUM", "MEDIUM", "COOL", "COOL")
        s_h1 = ("MEDIUM", "MEDIUM", "LOW", "LOW", "COOL", "COOL")
        s_h2_ineligible = ("MEDIUM", "MEDIUM", "HIGH", "HIGH", "COOL", "COOL")

        agent.set_q_value(s_curr, "R0_H0", 2.0)
        agent.set_q_value(s_h0, "R0_H0", 4.0)
        agent.set_q_value(s_h1, "R0_H1", 12.0)
        agent.set_q_value(s_h2_ineligible, "R0_H2", 999.0)  # Must be ignored!

        updated = agent.update(
            state=s_curr,
            action="R0_H0",
            reward=5.0,
            next_state={"R0_H0": s_h0, "R0_H1": s_h1, "R0_H2": s_h2_ineligible},
            terminal=False,
            next_eligible_actions=["R0_H0", "R0_H1"],
        )
        # max_future_q = max(4.0, 12.0) = 12.0
        # 2.0 + 0.5 * (5.0 + 0.8 * 12.0 - 2.0) = 2.0 + 0.5 * 12.6 = 8.3
        self.assertAlmostEqual(updated, 8.3, places=6)

    def test_valid_action_filtering_in_simulation_ignores_full_host_q(self):
        """Simulator transition excludes capacity-exhausted hosts from max Q(s', a')."""
        dc = DataCenter.create_standard_datacenter(
            num_racks=1, hosts_per_rack=2, cpu_per_host=8, ram_per_host=16, initial_temperature_c=25.0
        )
        agent = QLearningPlacementAgent(learning_rate=0.5, discount_factor=0.9, epsilon=0.0, seed=0)
        strategy = QLearningSimulatorStrategy(
            agent=agent, reward_config=self._simple_reward_config(), training=True
        )
        sim = Simulator(datacenter=dc, thermal_model=ThermalModel(ThermalConfig()))

        vm0 = VM(vm_id="v0", cpu_demand=8, ram_demand=16, arrival_time=0, duration=10)
        vm1 = VM(vm_id="v1", cpu_demand=4, ram_demand=8, arrival_time=1, duration=10)

        s0 = agent.discretize_state(vm0, dc.hosts[0], dc)
        agent.set_q_value(s0, "R0_H0", 2.0)
        agent.set_q_value(s0, "R0_H1", 1.0)

        # Put huge Q-value on R0_H0 in full state; R0_H0 will be INELIGIBLE for vm1!
        s_full_h0 = ("MEDIUM", "MEDIUM", "HIGH", "HIGH", "COOL", "COOL")
        agent.set_q_value(s_full_h0, "R0_H0", 500.0)
        s_avail_h1 = ("MEDIUM", "MEDIUM", "LOW", "LOW", "COOL", "COOL")
        agent.set_q_value(s_avail_h1, "R0_H1", 4.0)

        metrics = sim.run({0: [vm0], 1: [vm1]}, strategy=strategy, total_steps=2)

        # Only R0_H1 (Q=4.0) is valid for vm1 -> max_future_q = 4.0 (not 500.0!)
        # Q(s0, R0_H0) = 2.0 + 0.5 * [10.0 + 0.9 * 4.0 - 2.0] = 2.0 + 0.5 * 11.6 = 7.8
        self.assertAlmostEqual(agent.get_q_value(s0, "R0_H0"), 7.8, places=6)
        self.assertEqual(metrics.total_placed_vms, 2)
        for h in dc.hosts:
            self.assertLessEqual(h.used_cpu, h.total_cpu)
            self.assertLessEqual(h.used_ram, h.total_ram)

    def test_rejection_penalty_learning_and_backward_propagation(self):
        """Rejection applies negative reward without double-counting and propagates backward."""
        dc = DataCenter.create_standard_datacenter(
            num_racks=1,
            hosts_per_rack=1,
            cpu_per_host=4,
            ram_per_host=8,
            disk_io_per_host=1000.0,
            feature_set="cpu_ram_disk",
        )
        agent = QLearningPlacementAgent(
            learning_rate=0.5,
            discount_factor=0.9,
            epsilon=0.0,
            seed=0,
            feature_set="cpu_ram_disk",
        )
        strategy = QLearningSimulatorStrategy(
            agent=agent, reward_config=self._simple_reward_config(10.0, 10.0), training=True
        )
        sim = Simulator(datacenter=dc, thermal_model=ThermalModel(ThermalConfig()))

        vm0 = VM(vm_id="v0", cpu_demand=4, ram_demand=8, arrival_time=0, duration=10, disk_io_demand=500.0)
        vm1 = VM(vm_id="v1", cpu_demand=2, ram_demand=4, arrival_time=1, duration=10, disk_io_demand=600.0)
        schedule = {0: [vm0], 1: [vm1]}

        s0 = agent.discretize_state(vm0, dc.hosts[0], dc)

        # --- Episode 1 ---
        metrics1 = sim.run(schedule, strategy=strategy, total_steps=3)
        self.assertEqual(metrics1.total_placed_vms, 1)
        self.assertEqual(metrics1.total_rejected_vms, 1)
        self.assertEqual(strategy.stats.total_rejections, 1)  # No double counting
        self.assertAlmostEqual(strategy.last_episode_reward, 0.0, places=6)  # +10.0 + (-10.0)
        self.assertEqual(strategy.stats.total_q_updates, 2)

        # Rejection state captured when R0_H0 is saturated
        dc.hosts[0].used_cpu = 4
        dc.hosts[0].used_ram = 8
        dc.hosts[0].used_disk_io = 500.0
        s_rej = agent.discretize_rejection_state(vm1, dc)

        # Episode 1 Q-values:
        # Q(s0, R0_H0) = 0 + 0.5 * (10.0 + 0.9 * 0.0 - 0.0) = 5.0
        # Q(s_rej, REJECT) = 0 + 0.5 * (-10.0 - 0.0) = -5.0
        self.assertAlmostEqual(agent.get_q_value(s0, "R0_H0"), 5.0, places=6)
        self.assertAlmostEqual(agent.get_q_value(s_rej, agent.REJECT_ACTION), -5.0, places=6)

        # --- Episode 2 (same workload; Q(s_rej, REJECT)=-5.0 propagates to Q(s0, R0_H0)) ---
        sim.reset(initial_temp=25.0, workload_schedule=schedule)
        strategy.reset_episode()
        sim.run(schedule, strategy=strategy, total_steps=3)

        # Episode 2 Q-values:
        # Q(s0, R0_H0) = 5.0 + 0.5 * [10.0 + 0.9 * (-5.0) - 5.0] = 5.25 (vs 7.5 without propagation)
        # Q(s_rej, REJECT) = -5.0 + 0.5 * [-10.0 - (-5.0)] = -7.5
        self.assertAlmostEqual(agent.get_q_value(s0, "R0_H0"), 5.25, places=6)
        self.assertAlmostEqual(agent.get_q_value(s_rej, agent.REJECT_ACTION), -7.5, places=6)
        self.assertEqual(strategy.stats.total_rejections, 2)
        self.assertEqual(strategy.stats.total_q_updates, 4)

    def test_disk_capacity_rejection_enforced_and_penalized(self):
        """Disk-only rejection respects disk limit, avoids invalid state transitions, and learns negative Q."""
        dc = DataCenter.create_standard_datacenter(
            num_racks=1,
            hosts_per_rack=1,
            cpu_per_host=16,
            ram_per_host=64,
            disk_io_per_host=1000.0,
            feature_set="cpu_ram_disk",
        )
        agent = QLearningPlacementAgent(
            learning_rate=0.25, discount_factor=0.9, epsilon=0.0, feature_set="cpu_ram_disk"
        )
        strategy = QLearningSimulatorStrategy(
            agent=agent, reward_config=self._simple_reward_config(10.0, 8.0), training=True
        )
        sim = Simulator(datacenter=dc, thermal_model=ThermalModel(ThermalConfig()))

        vm0 = VM(vm_id="v0", cpu_demand=2, ram_demand=4, arrival_time=0, duration=10, disk_io_demand=700.0)
        vm1 = VM(vm_id="v1", cpu_demand=2, ram_demand=4, arrival_time=0, duration=10, disk_io_demand=500.0)

        metrics = sim.run({0: [vm0, vm1]}, strategy=strategy, total_steps=2)

        self.assertEqual(metrics.total_placed_vms, 1)
        self.assertEqual(metrics.total_rejected_vms, 1)
        self.assertEqual(metrics.summary()["disk_rejected_vms"], 1)
        self.assertEqual(dc.hosts[0].used_disk_io, 700.0)
        s_rej = agent.discretize_rejection_state(vm1, dc)
        # Terminal rejection update: 0 + 0.25 * (-8.0) = -2.0
        self.assertAlmostEqual(agent.get_q_value(s_rej, agent.REJECT_ACTION), -2.0, places=6)

    def test_terminal_transition_and_final_episode_decision_across_empty_steps(self):
        """Final VM decision in an episode is flushed at episode end with future Q = 0.0."""
        dc = DataCenter.create_standard_datacenter(
            num_racks=1, hosts_per_rack=2, cpu_per_host=8, ram_per_host=16
        )
        agent = QLearningPlacementAgent(learning_rate=0.5, discount_factor=0.9, epsilon=0.0, seed=0)
        strategy = QLearningSimulatorStrategy(
            agent=agent, reward_config=self._simple_reward_config(10.0, 10.0), training=True
        )
        sim = Simulator(datacenter=dc, thermal_model=ThermalModel(ThermalConfig()))

        vm_only = VM(vm_id="v_last", cpu_demand=2, ram_demand=4, arrival_time=1, duration=2)
        s0 = agent.discretize_state(vm_only, dc.hosts[0], dc)
        agent.set_q_value(s0, "R0_H0", 4.0)
        agent.set_q_value(s0, "R0_H1", 1.0)
        # Sentinel Q-value in another state that must NEVER be bootstrapped on terminal
        agent.set_q_value(("LARGE", "LARGE", "HIGH", "HIGH", "HOT", "CRITICAL"), "R0_H0", 1000.0)

        # Arrives at step 1, followed by empty steps 2, 3, 4
        sim.run({1: [vm_only]}, strategy=strategy, total_steps=5)

        # Final decision must use terminal target r = 10.0 (no gamma * max_future_q)
        # Q(s0, R0_H0) = 4.0 + 0.5 * (10.0 - 4.0) = 7.0
        self.assertAlmostEqual(agent.get_q_value(s0, "R0_H0"), 7.0, places=6)
        self.assertEqual(strategy.stats.total_q_updates, 1)
        self.assertAlmostEqual(strategy.last_episode_reward, 10.0, places=6)

    def test_terminal_flag_overrides_non_empty_next_state(self):
        """agent.update(..., terminal=True) always zeros out future Q even when next_state is given."""
        agent = QLearningPlacementAgent(learning_rate=0.4, discount_factor=0.95)
        s = ("SMALL", "SMALL", "LOW", "LOW", "COOL", "COOL")
        agent.set_q_value(s, "R0_H0", 2.0)

        new_q = agent.update(
            state=s,
            action="R0_H0",
            reward=7.0,
            next_state={"R0_H0": s, "R0_H1": s},
            terminal=True,
            next_eligible_actions=["R0_H0", "R0_H1"],
        )
        # Expected: 2.0 + 0.4 * (7.0 - 2.0) = 4.0
        self.assertAlmostEqual(new_q, 4.0, places=6)


if __name__ == "__main__":
    unittest.main()

