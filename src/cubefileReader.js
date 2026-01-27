// Helper function to find the latest run directory
async function findLatestRun() {
  let maxRun = null;
  let consecutiveFails = 0;
  const maxConsecutiveFails = 10; // Stop after n consecutive missing runs
  
  // Check sequentially and stop after consecutive failures
  for (let i = 1; i <= 1000; i++) {
    try {
      const response = await fetch(`../output/run${i}/cubefile_meta.json`, { method: 'HEAD' });
      if (response.ok) {
        maxRun = i;
        consecutiveFails = 0; // Reset counter on success
      } else {
        consecutiveFails++;
        if (consecutiveFails >= maxConsecutiveFails) break;
      }
    } catch (error) {
      consecutiveFails++;
      if (consecutiveFails >= maxConsecutiveFails) break;
    }
  }
  
  if (maxRun === null) {
    throw new Error("No run directories with run-number <=10 found in output folder. Please run a simulation first.");
  }
  
  return maxRun;
}

// This function reads the 'cubefile_metadata.json' file
export async function readMetadata(runNumber = null) {
  try {
    let metadataPath;
    if (runNumber !== null) {
      metadataPath = `../output/run${runNumber}/cubefile_meta.json`;
    } else {
      // Find the latest run directory
      runNumber = await findLatestRun();
      metadataPath = `../output/run${runNumber}/cubefile_meta.json`;
    }
    
    const response = await fetch(metadataPath);
    if (!response.ok) throw new Error("Failed to load JSON file with cubefile metadata.");
    const data = await response.json();
    data.runNumber = runNumber; // Add run number to metadata
    return data;
  } catch (error) {
    console.error(error);
  }
}

// This function reads a single cubefile based on the filename
// and returns the density data without the header in Number format
async function readCubefile(filename) {
  try {
    const response = await fetch(filename);
    if (!response.ok) throw new Error("Failed to load cubefile.");
    const text = await response.text();
    const lines = text.split("\n"); // Split into lines
    const dataLines = lines.slice(9); // Get lines starting from line 10
    const numbers = dataLines.join(" ").trim().split(/\s+/).map(Number);
    return numbers;
  } catch (error) {
    console.error(error);
  }
}

export function idx_to_int(x, y, z, nx, ny, nz) {
  return (z * nx * ny) + (y * nx) + x;
}

export function int_to_idx(i, nx, ny, nz) {
  let z = Math.floor(i / (nx * ny));
  i = i - (z * nx * ny);
  let y = Math.floor(i / nx);
  let x = i % nx;
  return [x, y, z];
}

export async function readAllCubefiles(timesteps, nx, ny, nz, filename, runNumber = null) {
  if (runNumber === null) {
    runNumber = await findLatestRun();
  }
  
  const dataArray = new Array(timesteps)

  // The 'dataArray' has following structure:
  // dataArray[timestep][xCoord][yCoord][zCoord]
  // Extraction logic based on the cubefile format
  for (let t = 0; t < timesteps; t++) {
    const cubefilePath = `../output/run${runNumber}/${filename}${t}.cube`;
    const numbers = await readCubefile(cubefilePath);

    dataArray[t] = new Float32Array(nx * ny * nz);
    let index = 0;

    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        for (let k = 0; k < nz; k++) {
          dataArray[t][idx_to_int(i, j, k, nx, ny, nz)] = numbers[index++];
        }
      }
    }
  }
  console.log(dataArray);
  return dataArray;
}