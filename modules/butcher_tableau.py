import yaml
from helpers.fraction_loader import get_fraction_loader
from config.config_loader import cfg

class ButcherTableau:
  def __init__(self, method):
    self.method = method

    with open("modules/butcher_tableaus.yaml", "r") as f:
      yaml_loader = get_fraction_loader()
      data = yaml.load(f, Loader=yaml_loader)

    self.a = data[method]["a"]
    self.b = data[method]["b"]
    self.c = data[method]["c"]
    self.stage = len(self.b)

    # for adaptive timestep methods
    if "b_hat" in data[method]:
      self.b_hat = data[method]["b_hat"]

    # Sum of b_i needs to be 1 for convergence
    assert abs(sum(self.b)-1) < float(cfg["math"]["eps"]), "Sum of b_i does not equal 1"
