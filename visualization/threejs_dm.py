# visualization/threejs_dm.py
import os, json, numpy as np
from pyscf import dft

def _make_grid_around_molecule(mol, nx=60, ny=60, nz=60, padding=3.0):
    R = mol.atom_coords(unit='Bohr')
    mins = R.min(axis=0) - padding
    maxs = R.max(axis=0) + padding
    x = np.linspace(mins[0], maxs[0], nx)
    y = np.linspace(mins[1], maxs[1], ny)
    z = np.linspace(mins[2], maxs[2], nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    coords = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    return (x, y, z, X, Y, Z, coords)

def _rho_from_Dao_and_AOvalues(D_ao, ao_values, shape):
    tmp = ao_values @ D_ao
    rho = np.einsum('ij,ij->i', tmp, ao_values)
    return rho.reshape(*shape)

def visualize_density_threejs(
    mol, C_mo, D_mo, out_dir,
    nx=60, ny=60, nz=60, padding=3.0,
    symmetrize=True, normalize=True, stem="density"
):
    """
    Build real-space rho(r) from MO density and write:
      - {stem}.bin  (Float32 raw volume, normalized 0..1 for viewing)
      - {stem}_meta.json (dimensions, axes min/max, rho_min, rho_max)
      - viewer.html (Three.js slice viewer that fetches the above)
    Return: (rho, (x,y,z))
    """
    os.makedirs(out_dir, exist_ok=True)

    Dm = np.array(D_mo, dtype=complex)
    if symmetrize:
        Dm = 0.5*(Dm + Dm.T)
    Dm = Dm.real

    # AO density: D_AO = C D C^T
    D_ao = C_mo @ Dm @ C_mo.T

    # Grid + AO eval
    x, y, z, X, Y, Z, coords = _make_grid_around_molecule(mol, nx, ny, nz, padding)
    ao = dft.numint.eval_ao(mol, coords, deriv=0)        # (N, nao)
    rho = _rho_from_Dao_and_AOvalues(D_ao, ao, (nx, ny, nz))

    # Save viewer assets
    rmin = float(rho.min()); rmax = float(rho.max())
    rho_vis = (rho - rmin)/(rmax - rmin) if normalize and (rmax > rmin) else rho
    rho_vis = np.asarray(rho_vis, dtype=np.float32)

    bin_path  = os.path.join(out_dir, f"{stem}.bin")
    meta_path = os.path.join(out_dir, f"{stem}_meta.json")
    html_path = os.path.join(out_dir, "viewer.html")

    # Write raw Float32 in C-order (x, y, z) with z fastest
    rho_vis.ravel(order="C").tofile(bin_path)

    meta = {
        "nx": int(nx), "ny": int(ny), "nz": int(nz),
        "xmin": float(x.min()), "xmax": float(x.max()),
        "ymin": float(y.min()), "ymax": float(y.max()),
        "zmin": float(z.min()), "zmax": float(z.max()),
        "rho_min": rmin, "rho_max": rmax,
        "filename": f"{stem}.bin",
        "normalized": bool(normalize),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f)

    # Tiny HTML+JS viewer (no Python formatting other than writing the file)
    viewer_html = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Electron density volume (slices)</title>
<style>
  html,body{margin:0;height:100%;background:#121212;color:#ddd;font:14px/1.35 system-ui,sans-serif}
  #app{width:100vw;height:100vh}
  .hud{position:fixed;top:10px;left:10px;background:rgba(0,0,0,.45);padding:8px 10px;border-radius:6px}
  .hud kbd{background:#222;border:1px solid #555;border-bottom-color:#333;padding:2px 5px;border-radius:4px}
  a{color:#9cf}
</style>
</head>
<body>
<div id="app"></div>
<div class="hud">
  <div><b>Controls</b>: Q/W (X slice), A/S (Y slice), Z/X (Z slice). Drag to orbit, scroll to zoom.</div>
  <div id="stats"></div>
</div>

<script src="https://unpkg.com/three@0.161.0/build/three.min.js"></script>
<script src="https://unpkg.com/three@0.161.0/examples/js/controls/OrbitControls.js"></script>
<script>
async function loadMeta(metaUrl){
  const res = await fetch(metaUrl);
  if(!res.ok) throw new Error("Failed to fetch meta: "+res.status);
  return await res.json();
}
async function loadBinary(binUrl, length){
  const res = await fetch(binUrl);
  if(!res.ok) throw new Error("Failed to fetch bin: "+res.status);
  const buf = await res.arrayBuffer();
  const arr = new Float32Array(buf);
  if(arr.length !== length) console.warn("Expected", length, "floats, got", arr.length);
  return arr;
}
function makeSliceTexture(vol, axis, index){
  const {nx,ny,nz,data} = vol;
  let w=0,h=0,getter=null;
  if(axis==='x'){ w=nz; h=ny; getter=(i,j)=>((index*ny + j)*nz + i); }
  if(axis==='y'){ w=nz; h=nx; getter=(i,j)=>((j*ny + index)*nz + i); }
  if(axis==='z'){ w=nx; h=ny; getter=(i,j)=>((i*ny + j)*nz + index); }
  const canvas = document.createElement('canvas'); canvas.width=w; canvas.height=h;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(w,h);
  for(let j=0;j<h;j++){
    for(let i=0;i<w;i++){
      const v = data[ getter(i,j) ];
      const c = Math.max(0, Math.min(255, Math.floor(v*255)));
      const k = (j*w + i)*4;
      img.data[k+0]=c; img.data[k+1]=c; img.data[k+2]=c; img.data[k+3]=255;
    }
  }
  ctx.putImageData(img,0,0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  return tex;
}
async function main(){
  const meta = await loadMeta("./{STEM}_meta.json".replace("{STEM}", "{STEM}"));
  const N = meta.nx*meta.ny*meta.nz;
  const data = await loadBinary("./{STEM}.bin".replace("{STEM}", "{STEM}"), N);

  const vol = { nx:meta.nx, ny:meta.ny, nz:meta.nz, data };
  const app = document.getElementById('app');
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x121212);
  const camera = new THREE.PerspectiveCamera(50, app.clientWidth/app.clientHeight, 0.1, 5000);
  camera.position.set(0, -vol.ny*1.5, vol.nz*1.2);
  const renderer = new THREE.WebGLRenderer({antialias:true}); renderer.setSize(app.clientWidth, app.clientHeight); app.appendChild(renderer.domElement);
  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.target.set(vol.nx/2, vol.ny/2, vol.nz/2); controls.update();
  scene.add(new THREE.AmbientLight(0xffffff,0.85));

  document.getElementById('stats').textContent =
    `Min/Max(ρ): ${meta.rho_min.toExponential(3)} / ${meta.rho_max.toExponential(3)} Bohr^-3`;

  let ix=Math.floor(vol.nx/2), iy=Math.floor(vol.ny/2), iz=Math.floor(vol.nz/2);
  const geoXY = new THREE.PlaneGeometry(vol.nx, vol.ny);
  const geoXZ = new THREE.PlaneGeometry(vol.nx, vol.nz);
  const geoYZ = new THREE.PlaneGeometry(vol.ny, vol.nz);

  const matXY = new THREE.MeshBasicMaterial({map: makeSliceTexture(vol, 'z', iz), side: THREE.DoubleSide});
  const matXZ = new THREE.MeshBasicMaterial({map: makeSliceTexture(vol, 'y', iy), side: THREE.DoubleSide});
  const matYZ = new THREE.MeshBasicMaterial({map: makeSliceTexture(vol, 'x', ix), side: THREE.DoubleSide});

  const meshXY = new THREE.Mesh(geoXY, matXY); meshXY.position.set(vol.nx/2, vol.ny/2, iz); scene.add(meshXY);
  const meshXZ = new THREE.Mesh(geoXZ, matXZ); meshXZ.rotation.x=Math.PI/2; meshXZ.position.set(vol.nx/2, iy, vol.nz/2); scene.add(meshXZ);
  const meshYZ = new THREE.Mesh(geoYZ, matYZ); meshYZ.rotation.y=Math.PI/2; meshYZ.position.set(ix, vol.ny/2, vol.nz/2); scene.add(meshYZ);

  function updateSlices(){
    matXY.map.dispose(); matXY.map = makeSliceTexture(vol, 'z', iz);
    matXZ.map.dispose(); matXZ.map = makeSliceTexture(vol, 'y', iy);
    matYZ.map.dispose(); matYZ.map = makeSliceTexture(vol, 'x', ix);
    meshXY.position.z = iz; meshXZ.position.y = iy; meshYZ.position.x = ix;
  }
  window.addEventListener('resize', ()=>{ camera.aspect=app.clientWidth/app.clientHeight; camera.updateProjectionMatrix(); renderer.setSize(app.clientWidth, app.clientHeight); });
  window.addEventListener('keydown', (e)=>{
    if(e.key==='q'||e.key==='Q') ix=Math.max(0,ix-1);
    if(e.key==='w'||e.key==='W') ix=Math.min(vol.nx-1,ix+1);
    if(e.key==='a'||e.key==='A') iy=Math.max(0,iy-1);
    if(e.key==='s'||e.key==='S') iy=Math.min(vol.ny-1,iy+1);
    if(e.key==='z'||e.key==='Z') iz=Math.max(0,iz-1);
    if(e.key==='x'||e.key==='X') iz=Math.min(vol.nz-1,iz+1);
    updateSlices();
  });
  (function animate(){ requestAnimationFrame(animate); renderer.render(scene,camera); })();
}
main().catch(err=>{ console.error(err); alert("Failed to load volume: "+err.message); });
</script>
</body>
</html>
""".replace("{STEM}", stem)

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(viewer_html)

    return rho, (x, y, z)
