import json
from pyscf.tools import cubegen

from pyscf import __config__


class CubefileGenerator:
  def __init__(self, nx=80, ny=80, nz=80, outfile="cubefile"):
    self.nx = nx
    self.ny = ny
    self.nz = nz

    self.outfile = outfile

    self.write_counter = 0

    # TOOD: One might also create a custom 'Cube' class as the
    # 'density' funtion does not take a grid origin as input parameter

  def write(self, mol, dm):
    outfile_name = f"output/{self.outfile}{self.write_counter}.cube"
    cubegen.density(mol, outfile_name, dm)
    self.write_counter += 1

  def write_metadata(self, simulation_method, propagation_method, timeframe, frames_interval):
    metadata = {
      "nx": self.nx,
      "ny": self.ny,
      "nz": self.nz,
      "timesteps": self.write_counter,
      "frames_interval": frames_interval,
      "filename": self.outfile,
      "propagation_method": propagation_method,
      "simulation_method": simulation_method,
      "timeframe": timeframe
      }
    with open("output/cubefile_meta.json", "w") as f:
      f.write(json.dumps(metadata, indent=4))
