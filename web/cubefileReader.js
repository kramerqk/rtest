import { CONFIG } from './config.js';

// Helper function to find the latest run directory by datetime run_id
async function findLatestRun() {
  try {
    // Fetch the list of directories in cubefiles folder
    const response = await fetch(`../${CONFIG.cubefilesDir}/`);
    if (!response.ok) {
      throw new Error("Failed to access cubefiles folder");
    }
    
    const html = await response.text();
    const parser = new DOMParser();
    const doc = parser.parseFromString(html, 'text/html');
    const links = doc.querySelectorAll('a');
    
    // Extract run_ids matching the datetime format YYYYMMDD_HHMMSS
    const runIdPattern = /^(\d{8}_\d{6})\/?$/;
    const runIds = [];
    
    for (const link of links) {
      const href = link.getAttribute('href');
      const match = href?.match(runIdPattern);
      if (match) {
        runIds.push(match[1]);
      }
    }
    
    if (runIds.length === 0) {
      throw new Error("No run directories found in cubefiles folder: " + `../${CONFIG.cubefilesDir}/` + ". Please run a simulation first.");
    }
    
    // Sort by datetime string (lexicographic sort works for YYYYMMDD_HHMMSS format)
    runIds.sort();
    const latestRunId = runIds[runIds.length - 1];
    
    return latestRunId;
  } catch (error) {
    console.error("Error finding latest run:", error);
    throw error;
  }
}

// This function reads the 'cubefile_metadata.json' file
export async function readMetadata(runId = null) {
  try {
    let metadataPath;
    if (runId !== null) {
      metadataPath = `../${CONFIG.cubefilesDir}/${runId}/cubefile_meta.json`;
    } else {
      // Find the latest run directory
      runId = await findLatestRun();
      metadataPath = `../${CONFIG.cubefilesDir}/${runId}/cubefile_meta.json`;
    }
    
    const response = await fetch(metadataPath);
    if (!response.ok) throw new Error("Failed to load JSON file with cubefile metadata.");
    const data = await response.json();
    data.runId = runId; // Add run ID to metadata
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

export async function readAllCubefiles(timesteps, nx, ny, nz, filename, runId = null) {
  if (runId === null) {
    runId = await findLatestRun();
  }
  
  const dataArray = new Array(timesteps)

  // The 'dataArray' has following structure:
  // dataArray[timestep][xCoord][yCoord][zCoord]
  // Extraction logic based on the cubefile format
  for (let t = 0; t < timesteps; t++) {
    const cubefilePath = `../${CONFIG.cubefilesDir}/${runId}/${filename}${t}.cube`;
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