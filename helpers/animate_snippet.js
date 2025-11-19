// Paste this into the console and
// set 'i' to the number of frames
// To start the animation, press <Enter>
// Sleeps 1 second between each frame

let numOfFrames = 20; // Equals number of cubefiles
let sleepTime = 1000; // In milliseconds
let cutoff = 0.1;     // Cutoff value used for skipping small
                      // absolute density differences

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

async function animate() {
  for (let i = 0; i < numOfFrames-1; i++) {
    drawTimestep(i, cutoff);
    console.log(`Running drawTimestep with i=${i}`);
    await sleep(sleepTime);
  }
}

animate();
