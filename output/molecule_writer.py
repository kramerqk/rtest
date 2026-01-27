import sys
import os

def write_molecule(mol, output_dir="output"):
  os.makedirs(output_dir, exist_ok=True)
  mol.tofile(os.path.join(output_dir, "mol.xyz"), "xyz")
