from dataclasses import field
from typing import List, Literal
import numpy as np
import logging

from tdhf.methods.shared.data import DataHandler, Data
# 1. Get Logger
logger = logging.getLogger("tdhf.methods.calculable")

class _CalculationInterval:
  """
  Track "already calculated" partitions of an interval.

  If delay == 0: all times in interval are considered calculable (no partition tracking).
  Otherwise: interval is partitioned into times start + i*delay, and we track which i are done.
  """

  start_time: float
  end_time: float
  delay: float
  partition_array: np.ndarray | None  # partitions the interval according to delay and 
                                      # tracks which partitions have been calculated

  def __init__(self, start_time: float, end_time: float, delay: float, label: str = ""):
    self.start_time = float(start_time)
    self.end_time = float(end_time)
    self.delay = float(delay)

    if self.delay < 0:
      raise ValueError("delay must be non-negative.")

    if self.delay == 0:
      self.partition_array = None
      return

    # Make interval end align to delay
    interval_length = self.end_time - self.start_time
    how_often_delay_fits = int(interval_length / self.delay)
    aligned_end = self.start_time + how_often_delay_fits * self.delay
    aligned_interval_length = aligned_end - self.start_time

    if aligned_end != self.end_time:
      logger.warning(
        f"{label}interval ({self.start_time}, {self.end_time}) not evenly divisible by delay "
        f"'{self.delay}'. Adjusting end time from {self.end_time} to {aligned_end}. "
        f"Adjustment: {self.end_time - aligned_end}"
      )
      self.end_time = aligned_end

    num_calculation_times = how_often_delay_fits + 1  # include both start and end
    self.partition_array = np.zeros(num_calculation_times, dtype=bool)
  
  def _get_index_and_time(self, current_time: float) -> tuple[int | None, float] | None:
    """
    Returns:
      - (partition `index`, corresponding `time`)
      if an uncalculated partition-time was found near `current_time` in the partition array.
      `time` is at most `delay` away from `current_time`.
      - (`None`, `0.0`) if `delay` == 0. When delay == 0, all times in interval are to be calculated, no partition tracking.
      - None if `current_time` is outside of interval.
    """
    if self.delay == 0:
      # Treat any time in [start, end] as to be calculated, no partition tracking.
      if current_time >= self.start_time and current_time <= self.end_time:
        return None, 0.0
      else:
        return None
    
    # Interval-relevant times are in [start_time, end_time + delay)
    if current_time < self.start_time or current_time >= self.end_time + self.delay:
      return None

    time_since_start = current_time - self.start_time
    partition_index = int(time_since_start / self.delay)
    partition_time = self.start_time + partition_index * self.delay
    # deviation = current_time - partition_time
    return partition_index, partition_time

  def _set_partition_calculated(self, partition_index: int) -> None:
    if self.partition_array is not None:
      self.partition_array[partition_index] = True

  def reset(self) -> None:
    if self.partition_array is not None:
      self.partition_array[:] = False


class _CalculationSchedule:
  """
  General-purpose when-to-calculate class + runtime tracking of calculated times.
  
  Partitions intervals, if provided, into an array of calculable times set apart by the specified delays.
  Tracks which partition-times or individually specified calculation-times have already been calculated.
  """

  calculation_mode: Literal["all", "defined_times"]
  calculation_delays: List[float] | None
  calculation_intervals: List[tuple[float, float]] | None
  calculation_times: List[float] | None

  # runtime state (initialized in _init_tracking)
  _calculation_intervals: List[_CalculationInterval] | None
  _calculation_times_set: set[float] | None

  def __init__(
    self,
    calculation_mode: Literal["all", "defined_times"],
    calculation_delays: List[float] | float | None = None,
    calculation_intervals: List[tuple[float, float]] | None = None,
    calculation_times: List[float] | None = None,
  ):
    

    # Validate inputs
    
    # if mode is 'all', no need for delays, intervals, or times
    if calculation_mode == "all":
      if any(
        [
          calculation_delays is not None,
          calculation_intervals is not None,
          calculation_times is not None,
        ]
      ):
        raise ValueError(
          "'calculation_delays', 'calculation_intervals', and 'calculation_times' "
          "must not be provided when 'calculation_mode' is 'all'."
        )
      self.calculation_mode = calculation_mode
      self.calculation_delays = None
      self.calculation_intervals = None
      self.calculation_times = None
      self._init_tracking()
      return
    
    # if calculation_mode is 'defined_times', either 
    # calculation_times or (calculation_intervals and calculation_delays) must be provided
    if calculation_mode == "defined_times":
      if all(
        [
          calculation_times is None,
          (calculation_intervals is None and calculation_delays is None),
        ]
      ):
        raise ValueError(
          "Either 'calculation_times' or both 'calculation_intervals' and "
          "'calculation_delays' must be provided when 'calculation_mode' is 'defined_times'."
        )
    
    # if calculation_intervals are provided, calculation_delays must also be provided, and vice versa
    if (calculation_intervals is not None) and (calculation_delays is None):
      raise ValueError(
        "'calculation_delays' must be provided when 'calculation_intervals' are provided."
      )
    if (calculation_delays is not None) and (calculation_intervals is None):
      raise ValueError(
        "'calculation_intervals' must be provided when 'calculation_delays' are provided."
      )
    
    # turn self.calculation_delays into a list of same delay for each interval
    if not isinstance(calculation_delays, list) and calculation_delays is not None:
      if isinstance(calculation_intervals, list):
        if len(calculation_intervals) > 0:
          calculation_delays = [calculation_delays] * len(calculation_intervals)
    
    # lentgths of calculation_delays and calculation_intervals must match
    if calculation_delays is not None:
      if len(calculation_delays) != len(calculation_intervals):
        raise ValueError(
          "Number of 'calculation_delays' must match number of 'calculation_intervals'."
        )
      if any(d < 0 for d in calculation_delays):
        raise ValueError("All calculation_delays must be non-negative.")
    
    # non-negative delays
    elif isinstance(calculation_delays, float):
      if float(calculation_delays) < 0:
        raise ValueError("calculation_delays must be non-negative.")

    # Input validation passed

    self.calculation_mode = calculation_mode
    self.calculation_delays = calculation_delays
    self.calculation_intervals = calculation_intervals
    self.calculation_times = calculation_times

    self._calculation_intervals = None
    self._calculation_times_set = None
    self._init_tracking()


  def _init_tracking(self) -> None:
    """
    Set up _calculation_intervals and _calculation_times_set if required
    """
    # only relevant for defined_times
    self._calculation_intervals = None
    self._calculation_times_set = None

    if self.calculation_mode != "defined_times":
      return

    if self.calculation_intervals is not None:
      self._calculation_intervals = []
      for idx, (start, end) in enumerate(self.calculation_intervals):
        delay = float(self.calculation_delays[idx])
        label = f"[schedule idx={idx}] "
        self._calculation_intervals.append(
          _CalculationInterval(start_time=start, end_time=end, delay=delay, label=label)
        )

    if self.calculation_times is not None:
      self._calculation_times_set = set(self.calculation_times)

  def reset_tracking(self) -> None:
    if self._calculation_intervals is not None:
      for interval in self._calculation_intervals:
        interval.reset()

  def is_time_to_calculate(self, current_time: float) -> bool:
    """
    True if either:
      - mode == "all" => always True
      - `current_time` is an exact match in `calculation_times`
      - `current_time` lies close to an uncalculated partition-time in any calculation_interval
      as determined by `_CalculationInterval._get_index_and_time(current_time)`
    """
    if self.calculation_mode == "all":
      return True

    # Check exact time list
    if self._calculation_times_set is not None and current_time in self._calculation_times_set:
      return True

    # Check interval partitions
    if self._calculation_intervals is not None:
      for interval in self._calculation_intervals:
        tup = interval._get_index_and_time(current_time)
        if tup is None:
          # current_time not in this interval
          continue
        partition_index, partition_time = tup
        if partition_index is None:
          # delay==0 within interval => always calculate
          return True
        if not interval.partition_array[partition_index]:
          # not yet calculated partition-time found
          # deviation = current_time - partition_time
          return True

    # should not reach here
    logger.warning("CalculationSchedule.is_time_to_calculate reached unexpected point.")
    return False

  def mark_calculated(self, time: float) -> None:
    """
    Mark the given `time` as having been calculated.
    """
    # Returns False if uncompleted interval time-partitions remain,
    # but none correspond to `time`.
    # Else returns True.
    # """
    if self.calculation_mode == "all":
      # no tracking
      return

    # If it was a specific requested time, nothing to track 
    # as we don't expect times to be simulated multiple times
    if self._calculation_times_set is not None and time in self._calculation_times_set:
      return

    if self._interval_trackers is None:
      # No intervals => nothing to mark
      return
    
    best = self._find_closest_interval_partition_index(current_time=time)
    if best is None:
      return

    best_interval_idx, partition_index = best
    itv = self._interval_trackers[best_interval_idx]
    if partition_index is not None:
      itv._set_partition_calculated(partition_index)

  def _find_closest_interval_partition_index(self, current_time: float) -> tuple[int, int | None] | None:
    """
    Finds the interval partition with a matching partition-time closest to `current_time` that has not yet been calculated.
    
    Returns:
      - tuple(`interval_idx`, `partition_index`) if found. `partition_index` may be None if `delay == 0` within interval
      - None if no remaining uncalculated interval partition-time lies within `delay` of `current_time`
    """
    if self._calculation_intervals is None:
      # No intervals
      return None

    candidates: List[tuple[int, int | None, float]] = []  # (interval_idx, partition_index, deviation)
    for idx, interval in enumerate(self._calculation_intervals):
      tup = interval._get_index_and_time(current_time)
      if tup is None:
        # current_time not in this interval
        continue

      partition_index, partition_time  = tup
      deviation = partition_time - current_time
      if partition_index is None:
        # delay==0 within interval
        candidates.append((idx, None, deviation))
        continue

      assert interval.partition_array is not None, "partition_array is None for interval with non-None partition_index"

      assert not interval.partition_array[partition_index], \
             "_find_closest_interval_partition_index found already-calculated partition_index."

      candidates.append((idx, partition_index, deviation))

    if not candidates:
      return None

    best_interval_idx, best_partition_index, _best_dev = min(candidates, key=lambda x: x[2])
    return best_interval_idx, best_partition_index

# class for things the program is supposed to claculate
class Calculable(_CalculationSchedule):
  user_name: str

  def __init__(
    self,
    user_name: str,
    name: str,
    calculation_mode: Literal["all", "defined_times"] = "all",
    calculation_delays: List[float] | float | None = None,
    calculation_intervals: List[tuple[float, float]] | None = None,
    calculation_times: List[float] | None = None,
    # TODO add axis and units info if custom user-definable calculable-calculating functions are ever implemented,
    # such that this information can be carried through from the input.yaml to the output plots
  ):
    self.user_name = user_name
    self.name = name
    super().__init__(
      calculation_mode=calculation_mode,
      calculation_delays=calculation_delays,
      calculation_intervals=calculation_intervals,
      calculation_times=calculation_times,
    )
  
  @classmethod
  def INDUCED_DIPOLE_DEFAULT(cls, axis: Literal["x", "y", "z"]) -> "Calculable":
    """
    Factory method to create a default induced dipole calculable along the specified axis.
    """
    if axis not in ["x", "y", "z"]:
      raise ValueError("axis must be 'x', 'y', or 'z'.")
    return cls(
      user_name=f"induced_dipole_{axis}_default",
      name=f"induced_dipole_{axis}",
      calculation_mode="all",
    )
  
  def is_time_to_calculate(self, current_time: float) -> bool:
    return super().is_time_to_calculate(current_time)
  
  def mark_calculated(self, time: float) -> None:
    super().mark_calculated(time)
    
  def reset_tracking(self) -> None:
    super().reset_tracking()