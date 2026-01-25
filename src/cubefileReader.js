// This function reads the 'cubefile_metadata.json' file
export async function readMetadata() {
  try {
    const response = await fetch("../output/cubefile_meta.json");
    if (!response.ok) throw new Error("Failed to load JSON file with cubefile metadata.");
    const data = await response.json();
    return data;
  } catch (error) {
    console.error(error);
  }
}

// This function reads a single cubefile baed on the filename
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
  let z = i / (nx * ny);
  i = i - (z * nx * ny);
  let y = i / nx;
  let x = i % nx;
  return (x, y, z);
}

export async function readAllCubefiles(timesteps, nx, ny, nz, filename) {
  const dataArray = new Array(timesteps)

  // The 'dataArray' has following structure:
  // dataArray[timestep][xCoord][yCoord][zCoord]
  // Extraction logic based on the cubefile format
  for (let t = 0; t < timesteps; t++) {

    const numbers = await readCubefile("../output/" + filename + t + ".cube");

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