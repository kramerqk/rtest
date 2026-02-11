/* ===================================
    THREEJS IMPORTS
====================================*/
import * as THREE from "three"
import {
  MapControls
} from "https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/controls/MapControls.js";
import {
  GUI
} from "https://cdn.jsdelivr.net/npm/lil-gui@0.21/+esm";

/* ===================================
    MY IMPORTS
====================================*/
import { CONFIG } from './config.js';
import {
  readMetadata,
  readAllCubefiles,
  idx_to_int
} from "./cubefileReader.js";

/* ===================================
    SCENE, CAMERA, RENDERER SETUP
====================================*/
const scene = new THREE.Scene();
scene.background = new THREE.Color("black");
scene.add(new THREE.AmbientLight(0x404040)); // Soft white light

const camera = new THREE.PerspectiveCamera(90, // Field of view
  window.innerWidth / window.innerHeight, // Aspect ratio
  0.1, 1000);
camera.position.set(60, 40, 60);

const renderer = new THREE.WebGLRenderer({
  canvas: document.querySelector("#mainCanvas"),
  antialias: true // Multisample anti-aliasing (MSAA)
})

renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(window.innerWidth, window.innerHeight);

/* ===================================
    CONTROLS SETUP
====================================*/

const controls = new MapControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.25;

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// FIXME: This still does not properly work...
const moveSpeed = 0.5;

const keys = {
  w: false,
  a: false,
  s: false,
  d: false
};

// Event listeners for keyboard input
window.addEventListener("keydown", (e) => {
  if (e.key.toLowerCase() in keys) keys[e.key.toLowerCase()] = true;
});

window.addEventListener("keyup", (e) => {
  if (e.key.toLowerCase() in keys) keys[e.key.toLowerCase()] = false;
});

const forward = new THREE.Vector3();
const right = new THREE.Vector3();
const up = new THREE.Vector3(0, 1, 0);


// Update camera position
function updateMovement() {
  camera.getWorldDirection(forward);
  forward.y = 0; // Disable vertical movement
  forward.normalize();

  const right = new THREE.Vector3();
  right.crossVectors(forward, up).normalize()

  if (keys.w) camera.position.addScaledVector(forward, moveSpeed);
  if (keys.s) camera.position.addScaledVector(forward, -moveSpeed);
  if (keys.a) camera.position.addScaledVector(right, moveSpeed);
  if (keys.d) camera.position.addScaledVector(right, -moveSpeed);
}

/* ===================================
    MOLECULE
====================================*/

// Atom colors
const colors = {
  "H": 0xecf0f1,
  "C": 0x2c3e50,
  "N": 0x2980b9,
  "O": 0xe74c3c
};

// Atom radii
const radius = {
  "H": 0.37,
  "C": 0.77,
  "N": 0.7,
  "O": 0.66
};

class Molecule {
  constructor(atoms = []) {
    this.atoms = atoms;
  }

  static async fromXYZ(filePath) {
    const response = await fetch(filePath);
    const text = await response.text();
    const lines = text.split("\n").filter(line => line.trim());

    // Skip the first two lines (XYZ header)
    const dataLines = lines.slice(2);

    const atoms = [];
    const regex = /^([HCNO]+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)$/;

    for (const line of dataLines) {
      const match = line.match(regex);
      if (match) {
        atoms.push({
          type: match[1],
          x: parseFloat(match[2]),
          y: parseFloat(match[3]),
          z: parseFloat(match[4])
        });
      }
    }

    return new Molecule(atoms);
  }

  getCenter() {
    let sumX = 0,
      sumY = 0,
      sumZ = 0;
    for (const atom of this.atoms) {
      sumX += atom.x;
      sumY += atom.y;
      sumZ += atom.z;
    }
    const n = this.atoms.length;
    return {
      x: sumX / n,
      y: sumY / n,
      z: sumZ / n
    };
  }

}

// Read molecule and add it to the scene
// This will use the run folder determined by readMetadata
async function loadAndDisplayMolecule() {
  const meta = await readMetadata();
  const molPath = `../${CONFIG.cubefilesDir}/${meta.runId}/mol.xyz`;
  
  Molecule.fromXYZ(molPath).then(mol => {
    const center = mol.getCenter();
    controls.target.set(center.x, center.y, center.z);
    mol.atoms.forEach((atom, i) => {
      const material = new THREE.MeshBasicMaterial({
        color: colors[atom.type]
      });
      const atomCircle = new THREE.Mesh(new THREE.SphereGeometry(radius[atom.type]), material);
      atomCircle.position.set(atom.x, atom.y, atom.z);
      scene.add(atomCircle);
    });
  });
}

loadAndDisplayMolecule();

/* ======================================================
   USER INTERFACE WITH CONTROLS AND INFO
====================================================== */

const params = {
  isoLevel: 0.02,
  timestep: 0,
  togglePlay: async () => {
    if (!state.isPlaying) {
      playCtrl.name("⏹ Stop");
      await playAnimation();
      playCtrl.name("▶ Play");
    } else {
      state.stopRequested = true;
    }
  }
};

// GUI for setting isovalue
const controlGui = new GUI({
  autoPlace: false
});
controlGui.title("Isosurface Controls and Simulation Info")
document.body.appendChild(controlGui.domElement);

const controlElement = controlGui.domElement;
controlElement.style.position = "absolute";
controlElement.style.top = "10px";
controlElement.style.left = "10px";
controlElement.style.zIndex = "1000";
controlElement.style.transform = "scale(1.3)";
controlElement.style.transformOrigin = "top left";

controlGui.add(params, "isoLevel", -0.05, 0.05, 0.000000000001)
  .name("Isovalue")
  .onChange(() => {
    if (state.dataArray) renderSingleTimestep(params.timestep);
  });

// Add info from simulation to GUI
async function addInfo() {

  const info = {
    "Filename": state.meta.filename,
    "Simulation method": state.meta.simulation_method,
    "Propagation method": state.meta.propagation_method,
    "Timeframe": state.meta.timeframe,
    "Timesteps": state.meta.timesteps,
    "Frames interval": state.meta.frames_interval
  }
  controlGui.add(info, "Filename").disable();
  controlGui.add(info, "Simulation method").disable();
  controlGui.add(info, "Propagation method").disable();
  controlGui.add(info, "Timeframe").disable();
  controlGui.add(info, "Timesteps").disable();
  controlGui.add(info, "Frames interval").disable();

}

// GUI for time controls
//let isPlaying = false;
//let stopAnimation = false;

const timeGui = new GUI({
  autoPlace: false
});
timeGui.title("Time Controls");
document.body.appendChild(timeGui.domElement);

const timeElement = timeGui.domElement;
timeElement.style.position = "absolute";
timeElement.style.bottom = "0";
timeElement.style.left = "0";
timeElement.style.width = "100%";
timeElement.style.zIndex = "1000";
timeElement.style.setProperty("--widget-height", "32px");
timeElement.style.setProperty("--font-size", "16px");

// Time slider
const timeCtrl = timeGui.add(params, "timestep", 0, 0, 1)
  .name("Time")
  .onChange((t => {
    if (state.isLoaded && !state.isPlaying) {
      renderFrame(t);
    }
  }));

// Play/Pause button
const playCtrl = timeGui
  .add(params, "togglePlay")
  .name("▶ Play");

/* ======================================================
   MARCHING CUBES VISUALISATION
====================================================== */

import {
  edgeTable,
  triTable
} from "./marchingCubeTables.js";

// Linear interpolare position where isosurface cuts an edge between two vertices
// We do not use higher interpolation as it does not significantly improve the image
const eps = 1e-6;

function interpolate(isolevel, p1, p2, v1, v2) {
  if (Math.abs(isolevel - v1) < eps) return p1;
  if (Math.abs(isolevel - v2) < eps) return p2;
  if (Math.abs(v1 - v2) < eps) return p1;
  const t = (isolevel - v1) / (v2 - v1);
  return new THREE.Vector3().lerpVectors(p1, p2, t);
}


// Draws one cubefile
// Description of the Algorithmus can be found in [Lorensen1987]
// This implementation is adapted from [Bourke1994]
function drawTimestep(data, nx, ny, nz, iso) {
  const vertices = [];
  const normals = [];

  // Reusable arrays
  const cubeVerts = Array.from({
    length: 8
  }, () => new THREE.Vector3());
  const cubeVals = new Float32Array(8);
  const vertList = Array.from({
    length: 12
  }, () => new THREE.Vector3());

  const up = new THREE.Vector3(0, 1, 0);
  const ab = new THREE.Vector3();
  const ac = new THREE.Vector3();
  const normal = new THREE.Vector3();

  for (let x = 0; x < nx - 1; x++) {
    for (let y = 0; y < ny - 1; y++) {
      for (let z = 0; z < nz - 1; z++) {

        // Set corners of the cube
        cubeVerts[0].set(x, y, z);
        cubeVerts[1].set(x + 1, y, z);
        cubeVerts[2].set(x + 1, y + 1, z);
        cubeVerts[3].set(x, y + 1, z);
        cubeVerts[4].set(x, y, z + 1);
        cubeVerts[5].set(x + 1, y, z + 1);
        cubeVerts[6].set(x + 1, y + 1, z + 1);
        cubeVerts[7].set(x, y + 1, z + 1);

        // Retrieve density value
        for (let i = 0; i < 8; i++) {
          const v = cubeVerts[i];
          const density = data[idx_to_int(v.x, v.y, v.z, nx, ny, nz)];
          if (!Number.isFinite(density)) {
            // For some edge cases the density is NaN
            // Probably because of a faulty reading of the cubefile
            cubeVals[i] = 0;
          } else {
            cubeVals[i] = density;
          }
        }

        // Generate 8-bit index for each voxel
        // This will be used to find the topology in the lookup table
        let cubeIndex = 0;
        for (let i = 0; i < 8; i++) {
          if (cubeVals[i] < iso) cubeIndex |= 1 << i;
        }

        const edges = edgeTable[cubeIndex];
        if (edges === 0) continue;

        // Interpolate edges
        if (edges & 1)
          vertList[0].copy(interpolate(iso, cubeVerts[0], cubeVerts[1], cubeVals[0], cubeVals[1]));
        if (edges & 2)
          vertList[1].copy(interpolate(iso, cubeVerts[1], cubeVerts[2], cubeVals[1], cubeVals[2]));
        if (edges & 4)
          vertList[2].copy(interpolate(iso, cubeVerts[2], cubeVerts[3], cubeVals[2], cubeVals[3]));
        if (edges & 8)
          vertList[3].copy(interpolate(iso, cubeVerts[3], cubeVerts[0], cubeVals[3], cubeVals[0]));
        if (edges & 16)
          vertList[4].copy(interpolate(iso, cubeVerts[4], cubeVerts[5], cubeVals[4], cubeVals[5]));
        if (edges & 32)
          vertList[5].copy(interpolate(iso, cubeVerts[5], cubeVerts[6], cubeVals[5], cubeVals[6]));
        if (edges & 64)
          vertList[6].copy(interpolate(iso, cubeVerts[6], cubeVerts[7], cubeVals[6], cubeVals[7]));
        if (edges & 128)
          vertList[7].copy(interpolate(iso, cubeVerts[7], cubeVerts[4], cubeVals[7], cubeVals[4]));
        if (edges & 256)
          vertList[8].copy(interpolate(iso, cubeVerts[0], cubeVerts[4], cubeVals[0], cubeVals[4]));
        if (edges & 512)
          vertList[9].copy(interpolate(iso, cubeVerts[1], cubeVerts[5], cubeVals[1], cubeVals[5]));
        if (edges & 1024)
          vertList[10].copy(interpolate(iso, cubeVerts[2], cubeVerts[6], cubeVals[2], cubeVals[6]));
        if (edges & 2048)
          vertList[11].copy(interpolate(iso, cubeVerts[3], cubeVerts[7], cubeVals[3], cubeVals[7]));

        // Build triangles
        const table = triTable[cubeIndex];
        for (let i = 0; table[i] !== -1; i += 3) {
          const a = vertList[table[i]];
          const b = vertList[table[i + 1]];
          const c = vertList[table[i + 2]];

          vertices.push(a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z);

          // Calculate normals
          ab.subVectors(b, a);
          ac.subVectors(c, a);
          normal.crossVectors(ab, ac).normalize();

          for (let k = 0; k < 3; k++) {
            normals.push(normal.x, normal.y, normal.z);
          }
        }
      }
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  geometry.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  geometry.computeBoundingSphere();

  return geometry;
}


/* ======================================================
   MATERIALS AND SHADERS
====================================================== */

// Create fresnel effect with custom shader written in GLSL
function makeFresnelMaterial(hexColor, opacity = 0.8) {
  return new THREE.ShaderMaterial({
    transparent: true,
    side: THREE.DoubleSide, // Render front and back
    uniforms: {
      color: {
        value: new THREE.Color(hexColor)
      },
      glowPower: {
        value: 2
      },
      opacity: {
        value: opacity
      }
    },
    vertexShader: `
            varying vec3 vNormal;
            varying vec3 vViewDir;
            void main() {
                vNormal = normalize(normalMatrix * normal); // Adjust normal for object transformation
                vec4 worldPos = modelViewMatrix * vec4(position, 1.0); // Vertex position in view space
                vViewDir = normalize(-worldPos.xyz); // Direction towards camera
                gl_Position = projectionMatrix * worldPos; // Map 3D point onto 2D screen
            }
        `,
    fragmentShader: `
            uniform vec3 color;
            uniform float glowPower;
            uniform float opacity;
            varying vec3 vNormal;
            varying vec3 vViewDir;
            void main() {
                float fresnel = pow(1.0 - dot(vNormal, vViewDir), glowPower); // Fresnel based on viewing angle
                vec3 glow = color * fresnel;
                gl_FragColor = vec4(glow + color * 0.2, opacity); // Final color
            }
        `
  });
}

/* ======================================================
   RENDERING CALL(S)
====================================================== */

let surfaceMeshPos = null;
let surfaceMeshNeg = null;

function renderSingleTimestep(t) {
  const {
    nx,
    ny,
    nz
  } = state.meta;
  const iso = params.isoLevel;

  if (surfaceMeshPos) {
    scene.remove(surfaceMeshPos);
    surfaceMeshPos.geometry.dispose();
    surfaceMeshPos.material.dispose();
  }
  if (surfaceMeshNeg) {
    scene.remove(surfaceMeshNeg);
    surfaceMeshNeg.geometry.dispose();
    surfaceMeshNeg.material.dispose();
  }

  surfaceMeshPos = new THREE.Mesh(
    drawTimestep(state.dataArray[t], nx, ny, nz, +iso),
    makeFresnelMaterial(0x00cec9, 0.75)
  );
  surfaceMeshPos.position.set(-nx / 2, -ny / 2, -nz / 2);
  scene.add(surfaceMeshPos);

  surfaceMeshNeg = new THREE.Mesh(
    drawTimestep(state.dataArray[t], nx, ny, nz, -iso),
    makeFresnelMaterial(0xff7675, 0.45)
  );
  surfaceMeshNeg.position.set(-nx / 2, -ny / 2, -nz / 2);
  scene.add(surfaceMeshNeg);
}

/* ======================================================
   ANIMATION SETUP
====================================================== */

const state = {
  meta: null,
  dataArray: null,
  isLoaded: false,
  isPlaying: false,
  stopRequested: false
};

// Initial loading of cubefiles and metadata
async function loadDensityData() {
  if (state.isLoaded) return;

  state.meta = await readMetadata();
  const {
    nx,
    ny,
    nz,
    timesteps,
    filename
  } = state.meta;

  addInfo();

  state.dataArray = await readAllCubefiles(
    timesteps, nx, ny, nz, filename
  );

  timeCtrl.max(timesteps - 1);
  state.isLoaded = true;
}

/* ======================================================
   ANIMATION
====================================================== */

function renderFrame(t) {
  if (!state.isLoaded) return;

  renderSingleTimestep(t);
}

async function playAnimation() {
  if (!state.isLoaded) return;
  await loadDensityData();

  state.isPlaying = true;
  state.stopRequested = false;

  for (let t = params.timestep; t < state.meta.timesteps; t++) {
    if (state.stopRequested) break;

    params.timestep = t;
    timeCtrl.updateDisplay();
    renderFrame(t);

    await new Promise(r => setTimeout(r, 50));
  }

  state.isPlaying = false;
}

function animate() {
  requestAnimationFrame(animate);
  updateMovement();
  controls.update();
  renderer.render(scene, camera);
}

animate();
loadDensityData();