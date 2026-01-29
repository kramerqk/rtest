import sys
import os

def write_molecule(mol, output_dir="output"):
  """Write molecule to XYZ file. Default is 'output' dir for cubefiles."""
  os.makedirs(output_dir, exist_ok=True)
  mol.tofile(os.path.join(output_dir, "mol.xyz"), "xyz")
