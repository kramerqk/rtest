import yaml
import re

fraction_pattern = re.compile(r"^(\d+)/(\d+)$")

def fraction_constructor(loader, node):
  value = loader.construct_scalar(node)
  match = fraction_pattern.match(value)
  if match:
    numerator = int(match.group(1))
    denominator = int(match.group(2))
    return numerator / denominator
  else:
    return value

def get_fraction_loader():
  class FractionLoader(yaml.SafeLoader):
    pass

  FractionLoader.add_implicit_resolver("!fraction", fraction_pattern, None)
  FractionLoader.add_constructor("!fraction", fraction_constructor)

  return FractionLoader
