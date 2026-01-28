# rename every file that starts with dipole_z_step_[number] such that the numbers are in sequence 
# from 0 to n without gaps

import os

input_dir = "out/images/"
files = os.listdir(input_dir)
dipole_files = [f for f in files if f.startswith("dipole_z_step_") and f.endswith(".png")]

# go through files in order and change the number to be sequential from 0 to n
dipole_files.sort(key=lambda x: int(x[len("dipole_z_step_"):-len(".png")]))
for new_index, filename in enumerate(dipole_files):
    old_path = os.path.join(input_dir, filename)
    new_filename = f"dipole_z_step_{new_index}.png"
    new_path = os.path.join(input_dir, new_filename)
    os.rename(old_path, new_path)
    