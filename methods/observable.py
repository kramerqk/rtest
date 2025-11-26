class Observable:
  def __init__(self, calculation_interval, observable_type):
    # TODO: change the list of allowed observables to yaml
    self.observable_type = observable_type
    self.calculation_interval = calculation_interval
