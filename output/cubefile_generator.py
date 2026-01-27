import json
from pyscf.tools import cubegen
from pyscf import __config__
import threading
from queue import Queue, Empty
import os
import re


class CubefileGenerator:
  def __init__(self, nx=50, ny=50, nz=50, outfile="cubefile", n_workers=14, subfolder_prefix="run", output_dir=None):
    self.nx = nx
    self.ny = ny
    self.nz = nz
    self.outfile = outfile
    self.write_counter = 0
    self.n_workers = n_workers
    self.subfolder_prefix = subfolder_prefix
    
    # Determine the output subfolder (or use provided one)
    if output_dir is None:
      self.output_dir = self._get_next_output_dir()
      os.makedirs(self.output_dir, exist_ok=True)
    else:
      self.output_dir = output_dir
    
    # Create queue and worker threads
    self._write_queue = Queue()
    self._worker_threads = []
    self._queue_size = 0
    self._files_written = 0
    self._lock = threading.Lock()
    self._init_workers()

  def _get_next_output_dir(self):
    """Find the next available run directory"""
    base_dir = "output"
    os.makedirs(base_dir, exist_ok=True)
    
    # Find all existing subdirectories matching the pattern
    pattern = re.compile(rf"^{re.escape(self.subfolder_prefix)}(\d+)$")
    max_num = 0
    
    for item in os.listdir(base_dir):
      full_path = os.path.join(base_dir, item)
      if os.path.isdir(full_path):
        match = pattern.match(item)
        if match:
          num = int(match.group(1))
          max_num = max(max_num, num)
    
    # Create next run directory
    next_num = max_num + 1
    return os.path.join(base_dir, f"{self.subfolder_prefix}{next_num}")

  def _init_workers(self):
    """Initialize the worker threads"""
    if not self._worker_threads:
      for _ in range(self.n_workers):
        t = threading.Thread(target=self._worker, daemon=True)
        t.start()
        self._worker_threads.append(t)

  def _worker(self):
    """Worker thread that handles cube file writing"""
    while True:
      try:
        task = self._write_queue.get(timeout=1)
        if task is None:  # Poison pill to stop worker
          break
        
        with self._lock:
          self._queue_size -= 1
        
        task_type, data = task
        if task_type == 'write':
          mol, dm, filename = data
          cubegen.density(
            mol, 
            filename, 
            dm,
            nx=self.nx, 
            ny=self.ny, 
            nz=self.nz,)
          with self._lock:
            self._files_written += 1
        elif task_type == 'metadata':
          metadata = data
          metadata_path = os.path.join(self.output_dir, "cubefile_meta.json")
          with open(metadata_path, "w") as f:
            f.write(json.dumps(metadata, indent=4))
        
        self._write_queue.task_done()
      except Empty:
        continue

  def write(self, mol, dm):
    outfile_name = os.path.join(self.output_dir, f"{self.outfile}{self.write_counter}.cube")
    self._write_queue.put(('write', (mol, dm, outfile_name)))
    with self._lock:
      self._queue_size += 1
    self.write_counter += 1

  def write_molecule(self, mol):
    """Write molecule file to the run directory"""
    mol_path = os.path.join(self.output_dir, "mol.xyz")
    mol.tofile(mol_path, "xyz")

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
      "timeframe": timeframe,
      "output_directory": self.output_dir
    }
    self._write_queue.put(('metadata', metadata))
    with self._lock:
      self._queue_size += 1

  def get_status(self):
    """Get current writing status"""
    with self._lock:
      return {
        'queued': self._queue_size,
        'written': self._files_written,
        'total': self.write_counter
      }

  def close(self):
    """Wait for all writes to complete"""
    self._write_queue.join()  # Wait for queue to empty
    # Send poison pills
    for _ in self._worker_threads:
      self._write_queue.put(None)
    # Wait for threads to finish
    for t in self._worker_threads:
      t.join()

  def __deepcopy__(self, memo):
    """Custom deepcopy that recreates workers in the new instance"""
    new_instance = CubefileGenerator(
      nx=self.nx,
      ny=self.ny,
      nz=self.nz,
      outfile=self.outfile,
      n_workers=self.n_workers,
      subfolder_prefix=self.subfolder_prefix,
      output_dir=self.output_dir  # Pass existing output_dir, don't create new one
    )
    new_instance.write_counter = self.write_counter
    return new_instance
