import yaml
import re

fraction_pattern = re.compile(r"^(-)?(\d+)\/(\d+)$")

def fraction_constructor(loader, node):
  value = loader.construct_scalar(node)
  match = fraction_pattern.match(value)
  if match:
    numerator = int(match.group(2))
    denominator = int(match.group(3))
    val = numerator / denominator
    if match.group(1) is not None: # contains '-'
      val *= -1
    return val

  else:
    return value

def get_fraction_loader():
  class FractionLoader(yaml.SafeLoader):
    pass

  FractionLoader.add_implicit_resolver("!fraction", fraction_pattern, None)
  FractionLoader.add_constructor("!fraction", fraction_constructor)

  return FractionLoader
