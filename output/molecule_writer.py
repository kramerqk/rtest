import sys
import os
from config.globals import OUTPUT_DIR

def write_molecule(mol, output_dir=None):
  if output_dir is None:
    output_dir = OUTPUT_DIR
  os.makedirs(output_dir, exist_ok=True)
  mol.tofile(os.path.join(output_dir, "mol.xyz"), "xyz")
