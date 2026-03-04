import numpy as np
from typing import List, Literal

# class that holds one data
class Data:
    _data: list # List of datapoints. F.e.: [time, value] 
    name: str  # Name of the data
    additional_info: dict | None  # Any additional information about the data
    check_duplicate_points: bool  # Whether to check for duplicate points
    # TODO add dimension info and check everytime a point is added
    
    def __init__(self, name: str, data: np.ndarray | list | None= None, additional_info: dict | None = None, check_duplicate_points: bool = True):
        if isinstance(data, np.ndarray):
            self._data = data.tolist()
        elif data is None:
            self._data = []
        else:
            self._data = data
        self.name = name
        self.additional_info = additional_info
        self.check_duplicate_points = check_duplicate_points

    def add_data_point(self, point: list, check_duplicate_points: bool = None):
        """Add a data point to the data structure.
        """
        # warning if there is already a point with (d-1) same values where d is the dimension of the data
        if check_duplicate_points is None:
            check_duplicate_points = self.check_duplicate_points
        if check_duplicate_points:
            prefix_len = len(point) - 1
            if prefix_len > 0:
                for existing_point in self._data:
                    if len(existing_point) != len(point):
                        raise ValueError("Data point dimension does not match existing data points.")
                    same_prefix = True
                    for i in range(prefix_len):
                        if not existing_point[i] == point[i]:
                            same_prefix = False
                            break
                    if same_prefix:
                        print(f"Existing point: {existing_point}, New point: {point}")
                        raise ValueError(
                            "Error: Adding a data point with at least (d-1) same values as an existing point."
                        )
            
        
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
    check_duplicate_points: bool  # Whether to check for duplicate points when adding new data points

    def __init__(self, check_duplicate_points: bool = False):
        self._data_list = []
        self.check_duplicate_points = check_duplicate_points

    def add_data(self, data: Data):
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
                    check_duplicate_points=self.check_duplicate_points
                )
            )

        for data in self._data_list:
            if data.name == name:
                data.add_data_point(point)
                return
    
    def get_data(self, name: str, error_if_missing=True, return_type: Literal["List", "Data", "Numpy"]="Numpy") -> list | Data | np.ndarray | None:
        """
        Get the data for a specific Data object by name.
        
        Returns:
            - List - returns the data as a list of data points
            - Data - returns the underlying Data object
            - Numpy - returns the data as a numpy array (newly created, expensive if called multiple times)
        """
        for data in self._data_list:
            if data.name == name:
                if return_type == "Data":
                    return data
                elif return_type == "Numpy":
                    return np.array(data.get_data())
                else:
                    return data.get_data()
        if not error_if_missing:
            return None
        raise ValueError(f"No data found with name: {name}")
    
    def __repr__(self):
        if not self._data_list:
            return "DataHandler(empty)"
        
        repr_str = f"DataHandler({len(self._data_list)} datasets):\n"
        for data in self._data_list:
            repr_str += f"  • {data.name}: {len(data.get_data())} points\n"
        return repr_str.rstrip()