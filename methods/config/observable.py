from dataclasses import field
from typing import List, Literal
import numpy as np


class ObservableCfg:
  def __init__(
    self, 
    user_name: str,
    observable_type: str,
    calculation_mode: Literal["all", "defined_times"], # set in validation
    calculation_delays: List[float] | float,
    calculation_intervals: List[tuple[float, float]] | None = None,
    calculation_times: List[float] | None = None,
    axis_units: str | None = None,
    axis_label: str | None = None,
  ):
    # TODO: change the list of allowed observables to yaml
    # DEBUG:
    if isinstance(calculation_intervals, list):
      for interval in calculation_intervals:
        assert(isinstance(interval, tuple) and len(interval) == 2)
    elif calculation_intervals is not None:
      assert(isinstance(calculation_intervals, tuple) and len(calculation_intervals) == 2)
    if isinstance(calculation_intervals, tuple):
      calculation_intervals = [calculation_intervals]
    self.user_name = user_name
    self.calculation_mode = calculation_mode
    self.observable_type = observable_type
    self.calculation_times = calculation_times
    self.calculation_intervals = calculation_intervals
    # if (calculation_intervals is None) and (calculation_times is None):
    #   # TODO change to warning? Or remove as it is already in input validation
    #   raise ValueError("At least one of 'calculation_intervals' or 'calculation_times' must be provided.")
    self.axis_units = axis_units
    self.axis_label = axis_label
    if isinstance(calculation_delays, list):
      if len(calculation_delays) != len(calculation_intervals):
        raise ValueError("Length of 'calculation_delays' must match length of 'calculation_intervals' if provided as a list.")
    if (calculation_intervals is not None) and (calculation_delays is None):
      raise ValueError("'calculation_delays' must be provided when 'calculation_intervals' is provided.")
    self.calculation_delays = calculation_delays

class ObservableInterval:
  start_time: float
  end_time: float
  delay: float # if delay == 0, all times in interval are to be calculated
  partition_array: np.ndarray | None
  
  def __init__(self, start_time: float, end_time: float, delay: float):
    self.start_time = start_time
    self.end_time = end_time
    self.delay = delay
    # check if end-start is evenly divisible by delay
    interval_length = end_time - start_time
    how_often_delay_fits = int(interval_length / delay)
    if start_time + how_often_delay_fits * delay != end_time:
      new_end = start_time + how_often_delay_fits * delay
      print(f"Warning: Observable interval ({start_time}, {end_time}) "
            f"not evenly divisible by delay '{delay}'. "
            f"Adjusting end time from {end_time} to {new_end}. Adjustment: {end_time - new_end}")
      self.end_time = new_end
      interval_length = self.end_time - self.start_time
    num_calculation_times = how_often_delay_fits + 1  # +1 to include both start and end
    if delay == 0:
      self.partition_array = None  # all times to be calculated
    else:
      self.partition_array = np.zeros(num_calculation_times, dtype=bool)
  
  # def _demands_calculation(self, current_time: float) -> bool:
  #   """
  #   check if current_time falls within the interval and requires calculation
  #   (i.e., has not yet been calculated and does not exceed interval by more than delay)
  #   """
  #   if self.delay == 0:
  #     return True  # all times to be calculated
  #   if current_time < self.start_time or current_time >= self.end_time + self.delay:
  #     return False  # outside of interval
  #   time_since_start = current_time - self.start_time
  #   partition_index = int(time_since_start / self.delay)
  #   if self.partition_array[partition_index] is False:
  #     return True
  #   return False
  
  def _get_partition_deviation(self, current_time: float) -> tuple[int, float] | None:
    """
    find the desired partition-index whose corresponding time is 
    closest to current_time without exceeding it by more than delay.
    
    Returns:
      - tuple(partition_index, deviation) if found
      - tuple(None, 0.0) if delay <= 0 (all times within interval are to be calculated)
      - None if current_time is outside of interval
    """
    if self.delay == 0:
      return None, 0.0  # all times to be calculated
    
    # find the desired partition-index whose corresponding time is closest to current_time without exceeding it by more than delay
    if current_time < self.start_time or current_time >= self.end_time + self.delay:
      return None  # outside of interval
    time_since_start = current_time - self.start_time
    partition_index = int(time_since_start / self.delay)
    # return both partition index and deviation from exact time
    partition_index_time = self.start_time + partition_index * self.delay
    deviation = current_time - partition_index_time
    return partition_index, deviation
  
  def _set_partition_calculated(self, partition_index: int):
    if self.partition_array is not None:
      self.partition_array[partition_index] = True
    return

class ObservableData:
  cfg: ObservableCfg
  values: list
  axis: list
  calculation_delays: List[float] | float | None
  calculation_times: List[float] | None
  calculation_intervals: List[ObservableInterval] | None
  axis_units: str | None
  axis_label: str | None
  calculation_mode: Literal["all", "defined_times"]  # "all": calculate at every simulated time; "defined_times": Uses calculation_times, calculation_delays and calculation_intervals
  
  def __init__(self, cfg: ObservableCfg):
    self.cfg: ObservableCfg = cfg
    self.values: list = []
    self.calculation_times = cfg.calculation_times
    self.calculation_delays = cfg.calculation_delays
    self.axis_units = cfg.axis_units
    self.axis_label = cfg.axis_label
    self.times = []
    self.calculation_intervals = None
    
    self.calculation_mode = cfg.calculation_mode
    
    if isinstance(cfg.calculation_delays, float):
      if cfg.calculation_delays < 0:
        raise ValueError("calculation_delays must be non-negative.")
    
    
    # for each interval, create a datastructure that partitions the interval according to its delay, such that times for which we have already calculated can be tracked
    # TODO if end-start does not evenly divide by delay, adjust end and warn user
    if self.calculation_mode == "defined_times":
      if cfg.calculation_intervals is not None:
        self.calculation_intervals = []
        for idx, (start, end) in enumerate(cfg.calculation_intervals):
          if isinstance(self.calculation_delays, list):
            delay = self.calculation_delays[idx]
          elif isinstance(self.calculation_delays, float):
            delay = self.calculation_delays
          else:
            # should never happen due to previous checks
            raise ValueError("calculation_delays must be provided when calculation_intervals are used.")
          
          # if delay <= 0:
          #   # all times in interval are to be calculated
          #   self.interval_partitions.append(None)
          #   continue
          
          # check if end-start is evenly divisible by delay
          interval_length = end - start
          how_often_delay_fits = int(interval_length / delay)
          if start + how_often_delay_fits * delay != end:
            new_end = start + how_often_delay_fits * delay
            print(f"Warning: Observable '{self.cfg.user_name}': calculation interval ({start}, {end}) "
                  f"in interval with idx={idx} not evenly divisible by delay '{delay}'. "
                  f"Adjusting end time from {end} to {start + how_often_delay_fits * delay}. Adjustment: {end - new_end}")
            end = new_end
            interval_length = end - start
          # self.calculation_intervals[idx] = (start, end)  # update end time if adjusted
            
          # # store partition in form of a numpy array of booleans, initialized to False. 
          # # Each element of the array at index i represents the time start + i*delay
          # num_calculation_times = how_often_delay_fits + 1  # +1 to include both start and end
          # partition_array = np.zeros(num_calculation_times, dtype=bool)
          # self.interval_partitions.append(partition_array)
          
          observable_interval = ObservableInterval(start_time=start, end_time=end, delay=delay)
          self.calculation_intervals.append(observable_interval)
        
      if self.calculation_times is not None:
        self.calculation_times_set = set(self.calculation_times)  # for faster lookup

  # def _get_delay_for_interval(self, interval_idx: int) -> float:
  #   # if self.calculation_delays is None:
  #   #   return None
  #   if isinstance(self.calculation_delays, list):
  #     return self.calculation_delays[interval_idx]
  #   elif isinstance(self.calculation_delays, float):
  #     return self.calculation_delays
  #   # else:
  #   #   # should never happen due to previous checks
  #   #   return None
  
  # def _interval_partition_index(self, current_time: float, interval_idx: int) -> tuple[int, float] | None:
  #   if self.calculation_intervals is None:
  #     return None
  #   start, end = self.calculation_intervals[interval_idx]
  #   delay = self._get_delay_for_interval(interval_idx)
    
  #   # find the desired partition-index whose corresponding time is closest to current_time without exceeding it by more than delay
  #   if current_time < start or current_time >= end + delay:
  #     return None  # outside of interval
  #   time_since_start = current_time - start
  #   partition_index = int(time_since_start / delay)
  #   # return both partition index and deviation from exact time
  #   partition_index_time = start + partition_index * delay
  #   deviation = current_time - partition_index_time
  #   return partition_index, deviation
  
  def add_data_point(self, value, time):

    if self.calculation_mode == "all":
      self.values.append(value)
      self.times.append(time)
      return
    
    # no need to track anything further for specific calculation times
    is_specific_time = time in self.calculation_times_set if (self.calculation_times is not None) else False
    
    # case: time isn't a specific calculation time, no calculation intervals defined
    if (not is_specific_time) and (self.calculation_intervals is None):
      raise ValueError(f"Time {time} does not correspond to any specific calculation time for observable '{self.cfg.user_name}', "
                       f"and no calculation intervals are defined.")
    
    # case: time isn't a specific calculation time, but calculation intervals are defined
    # tracking for calculation intervals
    if (not is_specific_time) and (self.calculation_intervals is not None):
      # mark the corresponding partition as calculated
      closest_tuple: tuple[int, int] | None = self._find_closest_interval_partition_index(
        current_time=time, 
        can_already_calculated=False
        )
      if closest_tuple is None:
        raise ValueError(f"Time {time} does not correspond to any calculation interval "
                         f"nor specific calculation time for observable '{self.cfg.user_name}'.")
      else:
        best_interval_idx, partition_index = closest_tuple
        self.calculation_intervals[best_interval_idx]._set_partition_calculated(partition_index)
    
    # case: time is a specific calculation time OR corresponds to a calculation interval
    self.values.append(value)
    self.times.append(time)
  
  def _find_closest_interval_partition_index(self, current_time: float) -> tuple[int, int] | None:
    """
    Finds the interval and it's partition index whose corresponding time is closest to current_time without exceeding it by more than delay.
    Only considers partitions that have not yet been calculated.
    Returns:
      - tuple(interval_idx, partition_index) if found. interval_idx may be None if all times in interval are to be calculated
      - None if no such interval/partition exists
    """
    # find the interval and partition index whose corresponding time is closest to current_time without exceeding it by more than delay
    # if self.calculation_intervals is None:
    #   return None
    # deviations: List[tuple[int, int, float]] = []  # (interval_idx, partition_index, deviation)
    # for idx, (start, end) in enumerate(self.calculation_intervals):
    #   partition_index_deviation_tuple = self._interval_partition_index(current_time, idx)
    #   if partition_index_deviation_tuple is None:
    #     continue  # current_time not in this interval
    #   partition_index, deviation = partition_index_deviation_tuple
    #   if can_already_calculated:
    #     deviations.append((idx, partition_index, deviation))
    #   else:
    #     # only consider if not already calculated
    #     if self.interval_partitions[idx][partition_index] is False:
    #       deviations.append((idx, partition_index, deviation))
    # if len(deviations) == 0:
    #   return None
    deviations: List[tuple[int, int, float]] = []  # (interval_idx, partition_index, deviation)
    for idx, observable_interval in enumerate(self.calculation_intervals):
      partition_index_deviation_tuple = observable_interval._get_partition_deviation(current_time)
      if partition_index_deviation_tuple is None:
        continue  # current_time not in this interval
      partition_index, deviation = partition_index_deviation_tuple
      # only consider if not already calculated
      if observable_interval is None:
        # all times to be calculated
        deviations.append((idx, partition_index, deviation))
      else:
        if observable_interval.partition_array[partition_index] is False:
          deviations.append((idx, partition_index, deviation))
    
    # pick the interval and partition with the smallest deviation
    if len(deviations) == 0:
      return None
    best_interval_idx, best_partition_index, best_deviation = min(deviations, key=lambda x: x[2])
    return best_interval_idx, best_partition_index
  
  def is_time_to_calculate(self, current_time: float) -> bool:
    # calculate observable as soon as a simulation-time exists (is simulated) at >= a desired calculation-time, 
    # but not exceeding an interval by more than delay. defined calculation time may currently be exceeded by any amount 
    
    # Currently, if no simulation-time is simulated within a given interval,
          # the observable is not calculated at all within that interval.
            # Could be changed such that at least one value is calculated for the interval in that case, IF a simulation-time is simulated
            # after the end of the interval, which would then be taken as either the value at the end time of the interval, or at its own time

    if self.calculation_mode == "all":
      return True  # calculate at every simulated time

    # Check specific calculation times
    if self.calculation_times is not None:
      if current_time in self.calculation_times_set:
        return True
    
    # check for uncalculated interval-time matching current time
    # if self.intervals is not None:
    #   # find closest interval partition index that has not yet been calculated
    #   closest_tuple = self._find_closest_interval_partition_index(
    #     current_time=current_time, 
    #     can_already_calculated=False
    #     )
    #   if closest_tuple is not None:
    #     best_interval_idx, partition_index = closest_tuple
    #     return True
    if self.calculation_intervals is not None:
      # find closest interval partition index that has not yet been calculated
      for idx, observable_interval in enumerate(self.calculation_intervals):
        # only use methods from the observable_interval object
        partition_index_deviation_tuple = observable_interval._get_partition_deviation(current_time)
        if partition_index_deviation_tuple is None:
          # current_time not in this interval
          continue 
        partition_index, deviation = partition_index_deviation_tuple
        if partition_index is None:
          # all times to be calculated
          return True
        else:
          if observable_interval.partition_array[partition_index] is False:
            return True
        
    
    return False