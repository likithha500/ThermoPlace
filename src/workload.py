
"""Workload generation module for ThermoPlace.

Provides:
1. Virtual Machine (VM) model supporting synthetic and real CPU traces.
2. Deterministic synthetic VM arrival generation (WorkloadGenerator).
3. Trace workload generation from real CPU utilization traces
   (TraceWorkloadGenerator).

Scientific & Modeling Assumptions:
- cpu_demand represents reserved CPU capacity used for placement.
- current_cpu_utilization represents dynamic CPU utilization from traces.
- current_actual_cpu = cpu_demand * (utilization / 100).
- RAM demand represents provisioned memory capacity. Missing RAM
  measurements are not fabricated.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import numpy as np

try:
    from src.dataset_loader import VMTrace
except ImportError:
    VMTrace = Any  # type: ignore


@dataclass
class VM:
    """Represents a Virtual Machine in the simulation."""

    vm_id: Union[int, str]
    cpu_demand: int
    ram_demand: int
    arrival_time: int
    duration: int = 0
    remaining_duration: int = 0
    cpu_trace: Optional[List[float]] = None
    current_sample_index: int = 0
    trace_id: Optional[str] = None
    loop_trace: bool = False
    disk_read_demand: float = 0.0
    disk_write_demand: float = 0.0
    disk_io_demand: float = 0.0
    disk_read_trace: Optional[List[float]] = None
    disk_write_trace: Optional[List[float]] = None
    timestamps: Optional[List[int]] = None

    def __post_init__(self):
        """Normalize trace data and initialize VM duration."""

        if self.cpu_trace is not None:
            if hasattr(self.cpu_trace, "cpu_samples"):
                if self.trace_id is None and hasattr(self.cpu_trace, "vm_id"):
                    self.trace_id = str(self.cpu_trace.vm_id)

                if (
                    self.disk_read_trace is None
                    and getattr(self.cpu_trace, "disk_read_samples", None)
                ):
                    self.disk_read_trace = [
                        float(x) for x in self.cpu_trace.disk_read_samples
                    ]

                if (
                    self.disk_write_trace is None
                    and getattr(self.cpu_trace, "disk_write_samples", None)
                ):
                    self.disk_write_trace = [
                        float(x) for x in self.cpu_trace.disk_write_samples
                    ]

                if (
                    self.timestamps is None
                    and getattr(self.cpu_trace, "timestamps", None)
                ):
                    self.timestamps = list(self.cpu_trace.timestamps)

                self.cpu_trace = [
                    float(x) for x in self.cpu_trace.cpu_samples
                ]

            elif isinstance(self.cpu_trace, (list, tuple)):
                self.cpu_trace = [float(x) for x in self.cpu_trace]

            if self.duration <= 0 and len(self.cpu_trace) > 0:
                self.duration = len(self.cpu_trace)

        if self.disk_read_trace is not None:
            if isinstance(self.disk_read_trace, (list, tuple)):
                self.disk_read_trace = [
                    float(x) for x in self.disk_read_trace
                ]

                if self.duration <= 0 and len(self.disk_read_trace) > 0:
                    self.duration = len(self.disk_read_trace)

        if self.disk_write_trace is not None:
            if isinstance(self.disk_write_trace, (list, tuple)):
                self.disk_write_trace = [
                    float(x) for x in self.disk_write_trace
                ]

                if self.duration <= 0 and len(self.disk_write_trace) > 0:
                    self.duration = len(self.disk_write_trace)

        # Initialize disk demands from the first available trace samples.
        if (
            self.disk_read_demand == 0.0
            and self.disk_read_trace
        ):
            self.disk_read_demand = float(self.disk_read_trace[0])

        if (
            self.disk_write_demand == 0.0
            and self.disk_write_trace
        ):
            self.disk_write_demand = float(self.disk_write_trace[0])

        if self.disk_io_demand == 0.0:
            self.disk_io_demand = (
                self.disk_read_demand + self.disk_write_demand
            )

        if self.remaining_duration == 0:
            self.remaining_duration = self.duration

    @property
    def current_cpu_utilization(self) -> Optional[float]:
        """Return the current CPU utilization percentage."""

        if self.cpu_trace is None or len(self.cpu_trace) == 0:
            return None

        if self.loop_trace:
            idx = self.current_sample_index % len(self.cpu_trace)
            return self.cpu_trace[idx]

        if self.current_sample_index < len(self.cpu_trace):
            return self.cpu_trace[self.current_sample_index]

        return None

    @property
    def current_actual_cpu(self) -> float:
        """Return actual CPU capacity currently utilized."""

        util = self.current_cpu_utilization

        if util is not None:
            return self.cpu_demand * (util / 100.0)

        return float(self.cpu_demand)

    @property
    def current_disk_read(self) -> Optional[float]:
        """Return current disk read throughput in KB/s."""

        if self.disk_read_trace:
            if self.loop_trace:
                idx = self.current_sample_index % len(self.disk_read_trace)
                return self.disk_read_trace[idx]

            if self.current_sample_index < len(self.disk_read_trace):
                return self.disk_read_trace[self.current_sample_index]

            return None

        return float(self.disk_read_demand)

    @property
    def current_disk_write(self) -> Optional[float]:
        """Return current disk write throughput in KB/s."""

        if self.disk_write_trace:
            if self.loop_trace:
                idx = self.current_sample_index % len(self.disk_write_trace)
                return self.disk_write_trace[idx]

            if self.current_sample_index < len(self.disk_write_trace):
                return self.disk_write_trace[self.current_sample_index]

            return None

        return float(self.disk_write_demand)

    @property
    def current_total_disk_io(self) -> float:
        """Return combined disk read and write throughput."""

        read = self.current_disk_read
        write = self.current_disk_write

        if read is None and write is None:
            return float(self.disk_io_demand)

        return float((read or 0.0) + (write or 0.0))

    @property
    def disk_read_throughput(self) -> float:
        """Alias for current disk read throughput."""

        value = self.current_disk_read
        return (
            float(value)
            if value is not None
            else float(self.disk_read_demand)
        )

    @property
    def disk_write_throughput(self) -> float:
        """Alias for current disk write throughput."""

        value = self.current_disk_write
        return (
            float(value)
            if value is not None
            else float(self.disk_write_demand)
        )

    @property
    def total_disk_io(self) -> float:
        """Alias for current total disk I/O."""

        return self.current_total_disk_io

    @property
    def total_disk_io_demand(self) -> float:
        """Return reserved disk I/O demand."""

        return float(self.disk_io_demand)

    @property
    def current_timestamp(self) -> Optional[int]:
        """Return the current observation timestamp in milliseconds."""

        if self.timestamps:
            if self.loop_trace:
                idx = self.current_sample_index % len(self.timestamps)
                return self.timestamps[idx]

            if self.current_sample_index < len(self.timestamps):
                return self.timestamps[self.current_sample_index]

        return None

    @property
    def has_trace(self) -> bool:
        """Check whether the VM has a CPU trace."""

        return self.cpu_trace is not None and len(self.cpu_trace) > 0

    @property
    def is_trace_finished(self) -> bool:
        """Check whether all CPU trace samples have been consumed."""

        if self.cpu_trace is None:
            return False

        if self.loop_trace:
            return False

        return self.current_sample_index >= len(self.cpu_trace)

    @property
    def total_trace_samples(self) -> int:
        """Return the total number of CPU trace samples."""

        return len(self.cpu_trace) if self.cpu_trace is not None else 0

    @property
    def remaining_trace_samples(self) -> int:
        """Return the number of remaining CPU trace samples."""

        if self.cpu_trace is None:
            return 0

        if self.loop_trace:
            return self.remaining_duration

        return max(
            0,
            len(self.cpu_trace) - self.current_sample_index
        )

    def tick(self) -> bool:
        """Advance VM execution by one simulation time step."""

        if self.cpu_trace is not None:
            if self.loop_trace and len(self.cpu_trace) > 0:
                self.current_sample_index += 1

            elif self.current_sample_index < len(self.cpu_trace):
                self.current_sample_index += 1

        self.remaining_duration -= 1

        return not self.is_finished()

    def is_finished(self) -> bool:
        """Check whether the VM has completed its execution."""

        if self.cpu_trace is not None and not self.loop_trace:
            if self.current_sample_index >= len(self.cpu_trace):
                return True

        return self.remaining_duration <= 0

    def reset(self) -> None:
        """Reset VM duration and trace position."""

        self.remaining_duration = self.duration
        self.current_sample_index = 0

    @classmethod
    def from_trace(
        cls,
        trace: Union["VMTrace", List[float]],
        vm_id: Optional[Union[int, str]] = None,
        cpu_demand: int = 2,
        ram_demand: int = 4,
        disk_io_demand: Optional[float] = None,
        disk_read_demand: Optional[float] = None,
        disk_write_demand: Optional[float] = None,
        arrival_time: int = 0,
        duration: Optional[int] = None,
        loop_trace: bool = False,
    ) -> "VM":
        """Create a VM using a real CPU trace and optional disk traces."""

        trace_id = None
        disk_read_samples = None
        disk_write_samples = None
        timestamps = None

        if hasattr(trace, "cpu_samples"):
            samples = list(trace.cpu_samples)
            trace_id = str(trace.vm_id)

            if vm_id is None:
                vm_id = trace.vm_id

            if getattr(trace, "disk_read_samples", None) is not None:
                disk_read_samples = [
                    float(x) for x in trace.disk_read_samples
                ]

            if getattr(trace, "disk_write_samples", None) is not None:
                disk_write_samples = [
                    float(x) for x in trace.disk_write_samples
                ]

            if getattr(trace, "timestamps", None) is not None:
                timestamps = list(trace.timestamps)

        else:
            samples = [float(s) for s in trace]

        if vm_id is None:
            vm_id = "vm_0"

        trace_len = len(samples)

        dur = (
            duration
            if duration is not None and duration > 0
            else trace_len
        )

        read_demand = (
            disk_read_demand
            if disk_read_demand is not None
            else 0.0
        )

        write_demand = (
            disk_write_demand
            if disk_write_demand is not None
            else 0.0
        )

        io_demand = (
            disk_io_demand
            if disk_io_demand is not None
            else 0.0
        )

        return cls(
            vm_id=vm_id,
            cpu_demand=cpu_demand,
            ram_demand=ram_demand,
            arrival_time=arrival_time,
            duration=dur,
            remaining_duration=dur,
            cpu_trace=samples,
            current_sample_index=0,
            trace_id=trace_id,
            loop_trace=loop_trace,
            disk_read_demand=read_demand,
            disk_write_demand=write_demand,
            disk_io_demand=io_demand,
            disk_read_trace=disk_read_samples,
            disk_write_trace=disk_write_samples,
            timestamps=timestamps,
        )


class WorkloadGenerator:
    """Generate deterministic synthetic VM workloads."""

    def __init__(
        self,
        seed: int = 42,
        total_time_steps: int = 100,
        arrival_rate_lambda: float = 2.0,
        cpu_options: Optional[List[int]] = None,
        ram_options: Optional[List[int]] = None,
        duration_min: int = 5,
        duration_max: int = 25,
        disk_options: Optional[List[float]] = None,
    ):
        self.seed = seed
        self.total_time_steps = total_time_steps
        self.arrival_rate_lambda = arrival_rate_lambda
        self.cpu_options = cpu_options or [1, 2, 4, 8]
        self.ram_options = ram_options or [2, 4, 8, 16]
        self.duration_min = duration_min
        self.duration_max = duration_max
        self.disk_options = disk_options

    def generate_workload(self) -> List[VM]:
        """Generate synthetic VMs across the configured time steps."""

        rng = np.random.default_rng(self.seed)
        vms: List[VM] = []
        vm_counter = 0

        for t in range(self.total_time_steps):
            num_arrivals = rng.poisson(
                lam=self.arrival_rate_lambda
            )

            for _ in range(num_arrivals):
                cpu = int(rng.choice(self.cpu_options))
                ram = int(rng.choice(self.ram_options))

                duration = int(
                    rng.integers(
                        self.duration_min,
                        self.duration_max + 1
                    )
                )

                if self.disk_options:
                    disk_io = float(rng.choice(self.disk_options))
                    disk_read = float(round(disk_io * 0.4, 2))
                    disk_write = float(round(disk_io * 0.6, 2))

                else:
                    disk_read = float(cpu * 2000.0)
                    disk_write = float(cpu * 3000.0)
                    disk_io = disk_read + disk_write

                vm = VM(
                    vm_id=vm_counter,
                    cpu_demand=cpu,
                    ram_demand=ram,
                    arrival_time=t,
                    duration=duration,
                    remaining_duration=duration,
                    disk_read_demand=disk_read,
                    disk_write_demand=disk_write,
                    disk_io_demand=disk_io,
                )

                vms.append(vm)
                vm_counter += 1

        return vms

    def generate_schedule_by_step(
        self,
        total_time_steps: Optional[int] = None,
    ) -> Dict[int, List[VM]]:
        """Generate a mapping of simulation steps to arriving VMs."""

        all_vms = self.generate_workload()

        steps = (
            total_time_steps
            if total_time_steps is not None
            else self.total_time_steps
        )

        if steps <= 0:
            raise ValueError(
                "total_time_steps must be greater than zero."
            )

        schedule: Dict[int, List[VM]] = {
            t: [] for t in range(steps)
        }

        for vm in all_vms:
            if vm.arrival_time in schedule:
                schedule[vm.arrival_time].append(vm)

        return schedule

    @staticmethod
    def reset_schedule(
        schedule: Dict[int, List[VM]]
    ) -> Dict[int, List[VM]]:
        """Reset all VMs in a synthetic workload schedule."""

        for vms in schedule.values():
            for vm in vms:
                vm.reset()

        return schedule


class TraceWorkloadGenerator:
    """Generate reproducible workloads from real CPU utilization traces.

    Every input trace is converted into exactly one VM.

    Arrival model:
        A fixed number of traces must be distributed over a fixed number
        of simulation steps. Independent Poisson arrivals could leave
        traces unassigned or require an unrealistic final-step overflow.

        Instead, Poisson-generated weights are used to distribute the
        fixed number of VMs across the available time steps. A multinomial
        allocation guarantees that every trace is assigned exactly once.

    This is a fixed-population, Poisson-weighted arrival model, not an
    unconstrained Poisson arrival process.
    """

    def __init__(
        self,
        traces: List[Union["VMTrace", List[float]]],
        cpu_options: Optional[List[int]] = None,
        ram_options: Optional[List[int]] = None,
        arrival_rate_lambda: float = 2.0,
        max_arrival_time: int = 50,
        seed: int = 42,
    ):
        self.traces = traces
        self.cpu_options = cpu_options or [1, 2, 4, 8]
        self.ram_options = ram_options or [2, 4, 8, 16]
        self.arrival_rate_lambda = arrival_rate_lambda
        self.max_arrival_time = max_arrival_time
        self.seed = seed

        if self.arrival_rate_lambda < 0:
            raise ValueError(
                "arrival_rate_lambda cannot be negative."
            )

    def _generate_arrival_times(
        self,
        total_traces: int,
        total_steps: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Allocate every trace to a valid simulation step."""

        if total_traces == 0:
            return np.array([], dtype=int)

        if total_steps <= 0:
            raise ValueError(
                "The number of simulation steps must be positive."
            )

        if self.arrival_rate_lambda == 0:
            # Even distribution when Poisson weighting is disabled.
            counts = np.full(
                total_steps,
                total_traces // total_steps,
                dtype=int,
            )

            remainder = total_traces % total_steps

            if remainder > 0:
                selected_steps = rng.permutation(total_steps)[:remainder]
                counts[selected_steps] += 1

        else:
            # Generate a Poisson weight for each valid time step.
            weights = rng.poisson(
                lam=self.arrival_rate_lambda,
                size=total_steps,
            ).astype(float)

            # Extremely unlikely, but handle the all-zero case safely.
            if weights.sum() == 0:
                weights = np.ones(total_steps, dtype=float)

            probabilities = weights / weights.sum()

            # Allocate the fixed population across all time steps.
            # The sum of counts is always exactly total_traces.
            counts = rng.multinomial(
                total_traces,
                probabilities,
            )

        arrival_times = np.repeat(
            np.arange(total_steps, dtype=int),
            counts,
        )

        # Shuffle so that trace ordering does not determine arrival order.
        rng.shuffle(arrival_times)

        return arrival_times

    def generate_workload(
        self,
        total_time_steps: Optional[int] = None,
    ) -> List[VM]:
        """Create exactly one VM for each input trace."""

        rng = np.random.default_rng(self.seed)
        vms: List[VM] = []

        total_traces = len(self.traces)

        if total_traces == 0:
            return vms

        total_steps = (
            total_time_steps
            if total_time_steps is not None
            else self.max_arrival_time
        )

        if total_steps <= 0:
            raise ValueError(
                "total_time_steps must be greater than zero."
            )

        arrival_times = self._generate_arrival_times(
            total_traces=total_traces,
            total_steps=total_steps,
            rng=rng,
        )

        for idx, trace in enumerate(self.traces):
            cpu = int(rng.choice(self.cpu_options))
            ram = int(rng.choice(self.ram_options))

            vm = VM.from_trace(
                trace=trace,
                vm_id=getattr(trace, "vm_id", f"vm_{idx}"),
                cpu_demand=cpu,
                ram_demand=ram,
                arrival_time=int(arrival_times[idx]),
            )

            vms.append(vm)

        vms.sort(
            key=lambda vm: (
                vm.arrival_time,
                str(vm.vm_id),
            )
        )

        if len(vms) != total_traces:
            raise RuntimeError(
                "Trace workload generation lost one or more VMs."
            )

        return vms

    def generate_schedule_by_step(
        self,
        total_time_steps: Optional[int] = None,
    ) -> Dict[int, List[VM]]:
        """Generate a schedule containing every trace exactly once."""

        steps = (
            total_time_steps
            if total_time_steps is not None
            else self.max_arrival_time
        )

        if steps <= 0:
            raise ValueError(
                "total_time_steps must be greater than zero."
            )

        all_vms = self.generate_workload(
            total_time_steps=steps
        )

        schedule: Dict[int, List[VM]] = {
            t: [] for t in range(steps)
        }

        for vm in all_vms:
            if not 0 <= vm.arrival_time < steps:
                raise ValueError(
                    f"VM {vm.vm_id} has invalid arrival time "
                    f"{vm.arrival_time} for {steps} steps."
                )

            schedule[vm.arrival_time].append(vm)

        scheduled_count = sum(
            len(vms) for vms in schedule.values()
        )

        if scheduled_count != len(self.traces):
            raise RuntimeError(
                f"Workload scheduling mismatch: "
                f"{len(self.traces)} traces loaded, "
                f"but {scheduled_count} VMs scheduled."
            )

        return schedule

    @staticmethod
    def reset_schedule(
        schedule: Dict[int, List[VM]]
    ) -> Dict[int, List[VM]]:
        """Reset all VMs for clean episode re-execution."""

        for vms in schedule.values():
            for vm in vms:
                vm.reset()

        return schedule
