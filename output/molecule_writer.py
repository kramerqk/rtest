import sys

def write_molecule(mol):
  mol.tofile("./output/mol.xyz", "xyz")
