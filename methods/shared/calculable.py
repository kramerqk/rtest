from dataclasses import field
from typing import List, Literal
import numpy as np
import logging

from methods.shared.data import DataHandler, Data
# 1. Get Logger
logger = logging.getLogger("OBSERVABLE")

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
    calculation_mode: Literal["all", "defined_times"],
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
  
  def is_time_to_calculate(self, current_time: float) -> bool:
    return super().is_time_to_calculate(current_time)
  
  def mark_calculated(self, time: float) -> None:
    super().mark_calculated(time)
    
  def reset_tracking(self) -> None:
    super().reset_tracking()

# class ObservableCfg(CalculationSchedule):
#   def __init__(
#     self,
#     user_name: str,
#     observable_type: Literal[
#       "induced_dipole_x",
#       "induced_dipole_y",
#       "induced_dipole_z",
#       "magnetic_moment",
#     ],
#     calculation_mode: Literal["all", "defined_times"],  # set in validation
#     calculation_delays: List[float] | float,
#     calculation_intervals: List[tuple[float, float]] | None = None,
#     calculation_times: List[float] | None = None,
#     axis_units: str | None = None,
#     axis_label: str | None = None,
#   ):
#     self.user_name = user_name
#     self.observable_type = observable_type
#     self.axis_units = axis_units
#     self.axis_label = axis_label

#     super().__init__(
#       calculation_mode=calculation_mode,
#       calculation_delays=calculation_delays,
#       calculation_intervals=calculation_intervals,
#       calculation_times=calculation_times,
#     )














# TODO combine ObservableCfg and ObservableData into one class
# class ObservableCfg:
#   def __init__(
#     self, 
#     user_name: str,
#     observable_type: Literal[
#         "induced_dipole_x",
#         "induced_dipole_y",
#         "induced_dipole_z",
#         "magnetic_moment",
#     ],
#     calculation_mode: Literal["all", "defined_times"], # set in validation
#     calculation_delays: List[float] | float,
#     calculation_intervals: List[tuple[float, float]] | None = None,
#     calculation_times: List[float] | None = None,
#     axis_units: str | None = None,
#     axis_label: str | None = None,
#   ):
#     self.user_name = user_name
#     self.calculation_mode = calculation_mode
#     self.observable_type = observable_type
#     self.calculation_times = calculation_times
#     self.calculation_intervals = calculation_intervals
#     self.axis_units = axis_units
#     self.axis_label = axis_label
#     if isinstance(calculation_delays, list):
#       if calculation_intervals is None:
#         raise ValueError(
#           "'calculation_intervals' must be provided when 'calculation_delays' is a list."
#         )
#       if len(calculation_delays) != len(calculation_intervals):
#         raise ValueError("Length of 'calculation_delays' must match length of 'calculation_intervals' if provided as a list.")
#     if (calculation_intervals is not None) and (calculation_delays is None):
#       raise ValueError("'calculation_delays' must be provided when 'calculation_intervals' is provided.")
#     self.calculation_delays = calculation_delays

# class ObservableInterval:
#   start_time: float
#   end_time: float
#   delay: float # if delay == 0, all times in interval are to be calculated
#   partition_array: np.ndarray | None
#   # store partition of the interval in form of a numpy array of booleans, initialized to False. 
#   # Each element of the array at index i represents the time start + i*delay
  
#   def __init__(self, start_time: float, end_time: float, delay: float):
#     self.start_time = start_time
#     self.end_time = end_time
#     self.delay = delay
#     # check if end-start is evenly divisible by delay
#     interval_length = end_time - start_time
#     how_often_delay_fits = int(interval_length / delay)
#     if start_time + how_often_delay_fits * delay != end_time:
#       new_end = start_time + how_often_delay_fits * delay
#       logger.warning(f"Interval ({start_time}, {end_time}) "
#             f"not evenly divisible by delay '{delay}'. "
#             f"Adjusting end time from {end_time} to {new_end}. Adjustment: {end_time - new_end}")
#       self.end_time = new_end
#       interval_length = self.end_time - self.start_time
#     num_calculation_times = how_often_delay_fits + 1  # +1 to include both start and end
#     if delay == 0:
#       self.partition_array = None  # all times to be calculated
#     else:
#       self.partition_array = np.zeros(num_calculation_times, dtype=bool)
  
#   def _get_partition_deviation(self, current_time: float) -> tuple[int, float] | None:
#     """
#     find the desired partition-index whose corresponding time is 
#     closest to current_time without exceeding it by more than delay.
    
#     Returns:
#       - tuple(partition_index, deviation) if found
#       - tuple(None, 0.0) if delay <= 0 (all times within interval are to be calculated)
#       - None if current_time is outside of interval
#     """
#     if self.delay == 0:
#       return None, 0.0  # all times to be calculated
    
#     # find the desired partition-index whose corresponding time is closest to current_time without exceeding it by more than delay
#     if current_time < self.start_time or current_time >= self.end_time + self.delay:
#       return None  # outside of interval
#     time_since_start = current_time - self.start_time
#     partition_index = int(time_since_start / self.delay)
#     # return both partition index and deviation from exact time
#     partition_index_time = self.start_time + partition_index * self.delay
#     deviation = current_time - partition_index_time
#     return partition_index, deviation
  
#   def _set_partition_calculated(self, partition_index: int):
#     if self.partition_array is not None:
#       self.partition_array[partition_index] = True
#     return

# class ObservableData:
#   cfg: ObservableCfg
#   values: list
#   times: list
#   calculation_intervals: List[ObservableInterval] | None  # Derived from cfg.calculation_intervals with tracking state
#   calculation_times_set: set | None  # Derived from cfg.calculation_times for fast lookup
#   # data_return: DataReturn
  
#   def __init__(self, cfg: ObservableCfg):
#     self.cfg: ObservableCfg = cfg
#     self.values: list = []
#     self.times: list = []
#     self.calculation_intervals: List[ObservableInterval] | None = None
#     self.calculation_times_set: set | None = None
    
#     if isinstance(cfg.calculation_delays, float):
#       if cfg.calculation_delays < 0:
#         raise ValueError("calculation_delays must be non-negative.")
    
    
#     # for each interval, create a datastructure that partitions the interval according to its delay, such that times for which we have already calculated can be tracked
#     # TODO if end-start does not evenly divide by delay, adjust end and warn user
#     if self.cfg.calculation_mode == "defined_times":
#       if cfg.calculation_intervals is not None:
#         self.calculation_intervals = []
#         for idx, (start, end) in enumerate(cfg.calculation_intervals):
#           if isinstance(self.cfg.calculation_delays, list):
#             delay = self.cfg.calculation_delays[idx]
#           elif isinstance(self.cfg.calculation_delays, float):
#             delay = self.cfg.calculation_delays
#           else:
#             # should never happen due to previous checks
#             raise ValueError("calculation_delays must be provided when calculation_intervals are used.")

#           # check if end-start is evenly divisible by delay
#           interval_length = end - start
#           how_often_delay_fits = int(interval_length / delay)
#           if start + how_often_delay_fits * delay != end:
#             new_end = start + how_often_delay_fits * delay
#             logger.warning(f"'{self.cfg.user_name}': calculation interval ({start}, {end}) "
#                   f"in interval with idx={idx} not evenly divisible by delay '{delay}'. "
#                   f"Adjusting end time from {end} to {start + how_often_delay_fits * delay}. Adjustment: {end - new_end}")
#             end = new_end
#             interval_length = end - start
#           # self.calculation_intervals[idx] = (start, end)  # update end time if adjusted
          
#           observable_interval = ObservableInterval(start_time=start, end_time=end, delay=delay)
#           self.calculation_intervals.append(observable_interval)
        
#       if self.cfg.calculation_times is not None:
#         self.calculation_times_set = set(self.cfg.calculation_times)  # for faster lookup

#   def add_data_point(self, value, time):

#     if self.cfg.calculation_mode == "all":
#       self.values.append(value)
#       self.times.append(time)
#       return
    
#     # no need to track anything further for specific calculation times
#     is_specific_time = time in self.calculation_times_set if (self.cfg.calculation_times is not None) else False
    
#     # case: time isn't a specific calculation time, no calculation intervals defined
#     if (not is_specific_time) and (self.calculation_intervals is None):
#       raise ValueError(f"Time {time} does not correspond to any specific calculation time for observable '{self.cfg.user_name}', "
#                        f"and no calculation intervals are defined.")
    
#     # case: time isn't a specific calculation time, but calculation intervals are defined
#     # tracking for calculation intervals
#     if (not is_specific_time) and (self.calculation_intervals is not None):
#       # mark the corresponding partition as calculated
#       closest_tuple: tuple[int, int] | None = self._find_closest_interval_partition_index(
#         current_time=time, 
#         )
#       if closest_tuple is None:
#         raise ValueError(f"Time {time} does not correspond to any calculation interval "
#                          f"nor specific calculation time for observable '{self.cfg.user_name}'.")
#       else:
#         best_interval_idx, partition_index = closest_tuple
#         self.calculation_intervals[best_interval_idx]._set_partition_calculated(partition_index)
    
#     # case: time is a specific calculation time OR corresponds to a calculation interval
#     self.values.append(value)
#     self.times.append(time)
  
#   def _find_closest_interval_partition_index(self, current_time: float) -> tuple[int, int] | None:
#     """
#     Finds the interval and it's partition index whose corresponding time is closest to current_time without exceeding it by more than delay.
#     Only considers partitions that have not yet been calculated.
#     Returns:
#       - tuple(interval_idx, partition_index) if found. interval_idx may be None if all times in interval are to be calculated
#       - None if no such interval/partition exists
#     """

#     deviations: List[tuple[int, int, float]] = []  # (interval_idx, partition_index, deviation)
#     for idx, observable_interval in enumerate(self.calculation_intervals):
#       partition_index_deviation_tuple = observable_interval._get_partition_deviation(current_time)
#       if partition_index_deviation_tuple is None:
#         continue  # current_time not in this interval
#       partition_index, deviation = partition_index_deviation_tuple
#       # only consider if not already calculated
#       if observable_interval is None:
#         # all times to be calculated
#         deviations.append((idx, partition_index, deviation))
#       else:
#         if not observable_interval.partition_array[partition_index]:
#           deviations.append((idx, partition_index, deviation))
    
#     # pick the interval and partition with the smallest deviation
#     if len(deviations) == 0:
#       return None
#     best_interval_idx, best_partition_index, best_deviation = min(deviations, key=lambda x: x[2])
#     return best_interval_idx, best_partition_index
  
#   def is_time_to_calculate(self, current_time: float) -> bool:
#     # calculate observable as soon as a simulation-time exists (is simulated) at >= a desired calculation-time, 
#     # but not exceeding an interval by more than delay. defined calculation time may currently be exceeded by any amount 
    
#     # Currently, if no simulation-time is simulated within a given interval,
#           # the observable is not calculated at all within that interval.
#             # Could be changed such that at least one value is calculated for the interval in that case, IF a simulation-time is simulated
#             # after the end of the interval, which would then be taken as either the value at the end time of the interval, or at its own time

#     if self.cfg.calculation_mode == "all":
#       return True  # calculate at every simulated time

#     # Check specific calculation times
#     if self.cfg.calculation_times is not None:
#       if current_time in self.calculation_times_set:
#         return True

#     if self.calculation_intervals is not None:
#       # find closest interval partition index that has not yet been calculated
#       for idx, observable_interval in enumerate(self.calculation_intervals):
#         # only use methods from the observable_interval object
#         partition_index_deviation_tuple = observable_interval._get_partition_deviation(current_time)
#         if partition_index_deviation_tuple is None:
#           # current_time not in this interval
#           continue 
#         partition_index, deviation = partition_index_deviation_tuple
#         if partition_index is None:
#           # all times to be calculated
#           return True
#         else:
#           if not observable_interval.partition_array[partition_index]:
#             # logger.info("########################################################################################################################################################################################################################################################################################################################################################")
#             return True
        
    
#     return False