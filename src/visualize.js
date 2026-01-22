import * as THREE from "three"
import {
    MapControls
} from "https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/controls/MapControls.js";

const scene = new THREE.Scene();
scene.background = new THREE.Color("black");

const camera = new THREE.PerspectiveCamera(90, // Field of view
    window.innerWidth / window.innerHeight, // Aspect ratio
    0.1, 1000);
camera.position.set(30, 0, 30); // Yoooo, what is this origin?!

const renderer = new THREE.WebGLRenderer({
    canvas: document.querySelector("#mainCanvas"),
})

renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(window.innerWidth, window.innerHeight);

const controls = new MapControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.25;

const voxelGroup = new THREE.Group();
scene.add(voxelGroup);

// Textbox with information on the molecule
import {
    GUI
} from "https://cdn.jsdelivr.net/npm/lil-gui@0.21/+esm";
const gui = new GUI({
    width: 500
});
const info = {
    label: "Simulation"
};
const labelController = gui.add(info, "label");
labelController.domElement.querySelector("input").disabled = true; // Disable editing
gui.domElement.style.position = "absolute";
gui.domElement.style.top = "20px";
gui.domElement.style.left = "20px";
document.body.appendChild(gui.domElement);

// Atom information
let colors = {
    "H": 0xecf0f1,
    "C": 0x2c3e50,
    "N": 0x2980b9,
    "O": 0xe74c3c
};
let radius = {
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
}

// Add the molecule itself
Molecule.fromXYZ("./output/mol.xyz").then(mol => {
    console.log(`Loaded ${mol.atoms.length} atoms`);
    mol.atoms.forEach((atom, i) => {
        const material = new THREE.MeshBasicMaterial({
            color: colors[atom.type]
        });
        const circle1 = new THREE.Mesh(new THREE.SphereGeometry(radius[atom.radius]), material);
        circle1.position.set(atom.x, atom.y, atom.z);
        scene.add(circle1);
    });
});

// Draws one cubefile / one timestep
async function drawTimestep(dataArray, t, cutoff, nx, ny, nz) {
    const data = dataArray[t];

    // Clear previous meshes
    while (voxelGroup.children.length > 0) {
        const obj = voxelGroup.children[0];
        voxelGroup.remove(obj);

        // Dispose old library entities to avoid memory leaks
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) obj.material.dispose();
    }

    const numLevels = 10; // Opacity levels
    const geometry = new THREE.BoxGeometry(1, 1, 1);

    // Precreate materials for positive (red) and negative (blue) values
    const posMaterials = [];
    const negMaterials = [];

    for (let i = 0; i < numLevels; i++) {
        const opacity = (i + 1) / numLevels;

        posMaterials.push(
            new THREE.MeshBasicMaterial({
                color: new THREE.Color().setHSL(0, 1, opacity * 0.5 + 0.25), // Red
                transparent: true,
                opacity,
                depthWrite: false,
            })
        );

        negMaterials.push(
            new THREE.MeshBasicMaterial({
                color: new THREE.Color().setHSL(0.66, 1, opacity * 0.5 + 0.25), // Blue
                transparent: true,
                opacity,
                depthWrite: false,
            })
        );
    }

    // Create InstancedMesh for better performance compared
    // to the normal mesh
    const posMeshes = posMaterials.map(
        (mat) => new THREE.InstancedMesh(geometry, mat, nx * ny * nz)
    );
    const negMeshes = negMaterials.map(
        (mat) => new THREE.InstancedMesh(geometry, mat, nx * ny * nz)
    );

    // Add all meshes to our 'voxelGroup' and set initial count to 0
    [...posMeshes, ...negMeshes].forEach((m) => {
        m.count = 0;
        voxelGroup.add(m);
    });

    const dummy = new THREE.Object3D(); // Provides basic object in 3D space
    // we can manipulate
    let totalCount = 0;

    for (let i = 0; i < nx; i++) {
        for (let j = 0; j < ny; j++) {
            for (let k = 0; k < nz; k++) {
                const v = data[idx_to_int(i, j, k, nx, ny, nz)];
                if (Math.abs(v) < cutoff) continue; // Skip small values for better
                // performance

                // Calculate the corresponding color and opacity based on the density value
                let level = Math.floor(Math.max(0, Math.min(Math.abs(v), 1)) * (numLevels - 1));
                const mesh = v >= 0 ? posMeshes[level] : negMeshes[level];

                dummy.position.set(i - nx / 2, j - ny / 2, k - nz / 2);
                dummy.updateMatrix(); // Recalculate object's transformation
                mesh.setMatrixAt(mesh.count, dummy.matrix); // Sets local transformation
                mesh.count++;
                totalCount++;
            }
        }
    }

    // Update instance matrices
    [...posMeshes, ...negMeshes].forEach((m) => {
        m.instanceMatrix.needsUpdate = true;
    });
}

window.drawTimestep = drawTimestep;

const light = new THREE.DirectionalLight("#ffffff", 1); // Soft white light
light.position.set(0, 0, 5);
scene.add(light);
scene.add(new THREE.AmbientLight(0x404040));

window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
});

// FIXME: This still does not properly work...
const moveSpeed = 2;
const keys = {
    w: false,
    a: false,
    s: false,
    d: false
};

window.addEventListener("keydown", (e) => {
    if (e.key.toLowerCase() in keys) keys[e.key.toLowerCase()] = true;
});

window.addEventListener("keyup", (e) => {
    if (e.key.toLowerCase() in keys) keys[e.key.toLowerCase()] = false;
});

function updateMovement() {
    const forward = new THREE.Vector3();
    camera.getWorldDirection(forward);
    forward.y = 0; // Disable vertical movement
    forward.normalize();

    const right = new THREE.Vector3();
    right.crossVectors(forward, new THREE.Vector3(0, 1, 0)).normalize();

    if (keys.w) camera.position.add(forward.clone().multiplyScalar(moveSpeed));
    if (keys.s) camera.position.add(forward.clone().multiplyScalar(-moveSpeed));
    if (keys.a) camera.position.add(right.clone().multiplyScalar(moveSpeed));
    if (keys.d) camera.position.add(right.clone().multiplyScalar(-moveSpeed));
}

function animate() {
    requestAnimationFrame(animate);

    updateMovement();
    controls.update();
    renderer.render(scene, camera);
}

animate();

import {
    readMetadata,
    readAllCubefiles,
    idx_to_int
} from "./cubefileReader.js";

function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

async function animateDensity() {

    const jsonData = await readMetadata();

    const nx = jsonData.nx;
    const ny = jsonData.ny;
    const nz = jsonData.nz;
    const timesteps = jsonData.timesteps;
    const filename = jsonData.filename;

    const dataArray = await readAllCubefiles(timesteps, nx, ny, nz, filename);

    const cutoff = 0.01;
    const sleepTime = 500;

    for (let i = 0; i < timesteps - 1; i++) {
        drawTimestep(dataArray, i, cutoff, nx, ny, nz);
        console.log(`Running drawTimestep with i=${i}.`);
        await sleep(sleepTime);
    }
}

await animateDensity();
