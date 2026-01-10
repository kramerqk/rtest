import warnings
import numpy as np
from typing import List

# class that holds one data
class Data:
    _data: list # List of datapoints. F.e.: [time, value]
    name: str  # Name of the data
    additional_info: dict  # Any additional information about the data
    check_duplicate_points: bool  # Whether to check for duplicate points
    
    def __init__(self, data: np.ndarray | list, name: str, additional_info: dict, check_duplicate_points: bool):
        if isinstance(data, np.ndarray):
            self._data = data.tolist()
        else:
            self._data = data
        self.name = name
        self.additional_info = additional_info
        self.check_duplicate_points = check_duplicate_points

    def add_data_point(self, point: list):
        """Add a data point to the data structure.
        """
        # warning if there is already a point with (d-1) same values where d is the dimension of the data
        if self.check_duplicate_points:
            for existing_point in self._data:
                num_different = 0
                for i in range(len(point)-1):
                    if existing_point[i] != point[i]:
                        num_different += 1
                    if num_different > 1:
                        break
                if num_different <= 1:
                    raise ValueError("Error: Adding a data point with at least (d-1) same values as an existing point.")
            
        
        if len(self._data) > 0:
            if len(point) != len(self._data[0]):
                raise ValueError("Data point dimension does not match existing data points.")
        self._data.append(point)
    
    def get_data(self) -> list:
        """Get the data.
        """
        return self._data

class DataHandler:
    _data_list: List[Data]  # List of Data objects

    def __init__(self, check_duplicate_points: bool = False):
        self._data_list = []

    def _add_data(self, data: Data):
        """Add a Data object to the handler.
        """
        self._data_list.append(data)
    
    def add_data_point(self, name: str, point: list, create_if_missing: bool = True):
        """Add a data point to a specific Data object by name.
        """
        if name not in [data.name for data in self._data_list]:
            if not create_if_missing:
                raise ValueError(f"No data found with name: {name} and create_if_missing is False.")
            self._data_list.append(
                Data(
                    data=[], 
                    name=name, additional_info={}, 
                    check_duplicate_points=False
                )
            )

        for data in self._data_list:
            if data.name == name:
                data.add_data_point(point)
                return
    
    def get_data(self, name: str, error_if_missing=True) -> list:
        """Get the data for a specific Data object by name.
        """
        for data in self._data_list:
            if data.name == name:
                return data.get_data()
        if not error_if_missing:
            return None
        raise ValueError(f"No data found with name: {name}")