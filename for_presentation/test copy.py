# rename every file that starts with dipole_z_step_[number] such that the numbers are in sequence 
# from 0 to n without gaps

import sys
import os
from config.globals import PROJECT_ROOT, FOR_PRESENTATION_IMAGES_DIR

# Add project root to Python path
sys.path.insert(0, str(PROJECT_ROOT))

input_dir = str(FOR_PRESENTATION_IMAGES_DIR)
files = os.listdir(input_dir)
dipole_files = [f for f in files if f.startswith("dipole_z_step_") and f.endswith(".png")]

# go through files in order and change the number to be sequential from 0 to n
dipole_files.sort(key=lambda x: int(x[len("dipole_z_step_"):-len(".png")]))
for new_index, filename in enumerate(dipole_files):
    old_path = os.path.join(input_dir, filename)
    new_filename = f"dipole_z_step_{new_index}.png"
    new_path = os.path.join(input_dir, new_filename)
    os.rename(old_path, new_path)
    