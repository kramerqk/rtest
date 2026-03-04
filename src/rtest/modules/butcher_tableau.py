import yaml
from importlib.resources import files
from rtest.helpers.fraction_loader import get_fraction_loader

MATH_EPS = 1e-14
class ButcherTableau:
  """
  Represents a Butcher tableau storing the coefficients
  for runge kutta propagation
  """
  def __init__(self, method):
    self.method = method

    # Access package data file using importlib.resources
    butcher_tableaus_yaml = files("rtest.modules").joinpath("butcher_tableaus.yaml")
    with butcher_tableaus_yaml.open("r") as f:
      yaml_loader = get_fraction_loader() # necessary to read fractional coefficients
      data = yaml.load(f, Loader=yaml_loader)

    self.a = data[method]["a"]
    self.b = data[method]["b"]
    self.c = data[method]["c"]
    self.stage = len(self.b)

    # For adaptive timestep methods
    if "b_hat" in data[method]:
      self.b_hat = data[method]["b_hat"]

    # Sum of b_i needs to be 1 for convergence
    assert abs(sum(self.b)-1) < float(MATH_EPS), "Sum of b_i does not equal 1"
