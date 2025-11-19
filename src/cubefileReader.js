let nx;
let ny;
let nz;
let timesteps;
let dataArray;
let dataArrayPromise;

// This function reads the 'cubefile_metadata.json' file
async function readMetadata() {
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

async function readAllCubefiles() {
dataArrayPromise = new Promise(async (resolve) => {
  dataArray = new Array(timesteps)

  // The 'dataArray' has following structure:
  // dataArray[timestep][xCoord][yCoord][zCoord]
  // Extraction logic based on the cubefile format
  for (let t = 0; t < timesteps; t++) {

    const numbers = await readCubefile("../output/cubefile" + t + ".cube");

    dataArray[t] = new Array(nx);
    let index = 0;

    for (let i = 0; i < nx; i++) {
      dataArray[t][i] = new Array(ny);
      for (let j = 0; j < ny; j++) {
        dataArray[t][i][j] = new Array(nz);
        for (let k = 0; k < nz; k++) {
          dataArray[t][i][j][k] = numbers[index++];
        }
      }
    }
  }
  resolve(dataArray);
  console.log(dataArray);
});
return dataArrayPromise;
}

async function main() {

  const jsonData = await readMetadata();

  nx = jsonData.nx;
  ny = jsonData.ny;
  nz = jsonData.nz;
  timesteps = jsonData.timesteps;

  await readAllCubefiles();
  console.log("Done with reading.");
}

main();


