class Observable:
  def __init__(
    self, 
    user_name: str,
    calculation_interval: int,
    observable_type: str,
  ):
    # TODO: change the list of allowed observables to yaml
    self.user_name = user_name
    self.observable_type = observable_type
    self.calculation_interval = calculation_interval
