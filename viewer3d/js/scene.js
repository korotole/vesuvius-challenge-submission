// The three.js side: every voxel of the shown box is a point; colour (turbo) and the layer / band / event
// filters are evaluated on the GPU.  Besides the voxels: the face, the prediction, the box and its ticks.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BACKGROUND, BOX_COLOUR, FACE_COLOUR, PRED_COLOUR, PRED_LEVEL, PRED_Z, MAX_LAYERS } from './config.js';
import { sortVoxels } from './voxelsort.js';

const VERTEX_SHADER = `
  attribute float val; uniform float uT, uZs, uSize, uZlo, uZhi, uBand, uBs, uBh, uR, uExc; uniform float uQ[${MAX_LAYERS}]; uniform sampler2D uDown; varying vec3 vC;
  vec3 turbo(float x) { x = clamp(x, 0., 1.); float x2 = x*x, x3 = x2*x, x4 = x2*x2, x5 = x4*x;
    return clamp(vec3(0.13572138 + 4.61539260*x - 42.66032258*x2 + 132.13108234*x3 - 152.94239396*x4 + 59.28637943*x5,
                      0.09140261 + 2.19418839*x + 4.84296658*x2 - 14.18503333*x3 + 4.27729857*x4 + 2.82956604*x5,
                      0.10667330 + 12.64194608*x - 60.58204836*x2 + 110.36276771*x3 - 89.90310912*x4 + 27.34824973*x5), 0., 1.); }
  void main() {
    bool hide = position.z < uZlo || position.z > uZhi;
    if (uBand > .5) { float d = texture2D(uDown, vec2((position.x + .5) / uR, (position.y + .5) / uR)).r * 255. / 4.;
                      hide = hide || abs(position.z - d - uBs) > uBh; }
    if (uExc > .5) hide = hide || val <= uQ[int(position.z)];
    gl_Position = hide ? vec4(2., 2., 2., 1.) : projectionMatrix * modelViewMatrix * vec4(position.x, uR - position.y, position.z * uZs, 1.);
    gl_PointSize = uSize; vC = turbo(0.15 + 0.8 * (val - uT) / max(1e-3, 1. - uT)); }`;
const FRAGMENT_SHADER = `varying vec3 vC; void main() { gl_FragColor = vec4(vC, 1.); }`;

const FILTERS = { band: 'uBand', events: 'uExc' };      // name of setFilter -> 0/1 uniform of the vertex shader

export class VoxelScene {
  // D layers, regions of R px; band = { shift, half } of the face band in layers (index.json)
  constructor({ D, R, band = {} }) {
    this.D = D; this.R = R;
    this.L = R;                    // side of the shown box in px
    this.origin = [0, 0];          // x, y of the box in the segment, for the ticks
    this.clouds = new Map();       // id -> voxel cloud; filled by keepCloud
    this.cloud = null;             // the shown one

    this.scene = new THREE.Scene(); this.scene.background = new THREE.Color(BACKGROUND);
    this.camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 1, R * 40);
    this.camera.up.set(0, 0, 1); this.resetCamera();
    this.renderer = new THREE.WebGLRenderer({ antialias: false });
    this.renderer.setPixelRatio(devicePixelRatio || 1); this.renderer.setSize(innerWidth, innerHeight);
    document.body.appendChild(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true; this.controls.dampingFactor = 0.08;

    this.uniforms = { uT: { value: 0.5 }, uZs: { value: 4 }, uSize: { value: 2 }, uZlo: { value: 0 }, uZhi: { value: D - 1 },
                      uBand: { value: 0 }, uBs: { value: band.shift || 0 }, uBh: { value: band.half || 2 }, uR: { value: R }, uDown: { value: null },
                      uExc: { value: 0 }, uQ: { value: new Float32Array(MAX_LAYERS) } };
    const material = new THREE.ShaderMaterial({ uniforms: this.uniforms, vertexShader: VERTEX_SHADER, fragmentShader: FRAGMENT_SHADER });
    this.points = new THREE.Points(new THREE.BufferGeometry(), material);
    const flat = colour => new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ size: 1.5, color: colour, sizeAttenuation: false }));
    this.layers = { face: flat(FACE_COLOUR), pred: flat(PRED_COLOUR) };      // names of setLayerVisible
    this.points.frustumCulled = this.layers.face.frustumCulled = this.layers.pred.frustumCulled = false;
    this.box = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: BOX_COLOUR }));
    this.axes = new THREE.Group();
    this.scene.add(this.points, this.layers.face, this.layers.pred, this.box, this.axes);
  }

  // Render continuously.
  start() {
    const loop = () => { this.controls.update(); this.renderer.render(this.scene, this.camera); requestAnimationFrame(loop); };
    loop();
  }

  // Centre the rendering in the part of the window right of `left` px.
  layout(left) {
    this.camera.aspect = innerWidth / innerHeight; this.camera.setViewOffset(innerWidth, innerHeight, -left / 2, 0, innerWidth, innerHeight);
    this.camera.updateProjectionMatrix(); this.renderer.setSize(innerWidth, innerHeight);
  }

  // The side of the box that the next surface and clouds have; the camera steps back to see all of it.
  setBoxSide(L) { this.L = L; this.resetCamera(); }

  resetCamera() { this.camera.position.set(this.L * 0.5, -this.L * 0.75, this.L * 1.15); }

  // The box at region `reg` (row, col): face depth `down` (layer * 4) and prediction `pred`, both L x L.
  setSurface(reg, down, pred) {
    const L = this.L, U = this.uniforms;
    this.origin = [reg[1] * this.R, reg[0] * this.R];
    if (U.uDown.value) U.uDown.value.dispose();
    const t = new THREE.DataTexture(down, L, L, THREE.RedFormat); t.needsUpdate = true; U.uDown.value = t; U.uR.value = L;
    const fp = new Float32Array(L * L * 3), pp = [];
    for (let i = 0; i < L * L; i++) {
      const x = i % L, y = L - (i / L | 0); fp[3 * i] = x; fp[3 * i + 1] = y; fp[3 * i + 2] = down[i] / 4;
      if (pred[i] > PRED_LEVEL) pp.push(x, y, PRED_Z);
    }
    this.layers.face.geometry.setAttribute('position', new THREE.BufferAttribute(fp, 3));
    this.layers.pred.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pp), 3));
  }

  // Stretch of the depth axis; redraws the box and its ticks (x and y in px of the whole segment, z in layers).
  setDepthScale(f) {
    const L = this.L, D = this.D, [x0, y0] = this.origin;
    this.uniforms.uZs.value = f; this.layers.face.scale.set(1, 1, f); this.layers.pred.scale.set(1, 1, f);
    const z = (D - 1) * f, p = [], e = (a, b) => p.push(...a, ...b);
    for (const zz of [0, z]) { e([0, 0, zz], [L, 0, zz]); e([L, 0, zz], [L, L, zz]); e([L, L, zz], [0, L, zz]); e([0, L, zz], [0, 0, zz]); }
    for (const [x, y] of [[0, 0], [L, 0], [L, L], [0, L]]) e([x, y, 0], [x, y, z]);
    this.axes.children.forEach(sp => { sp.material.map.dispose(); sp.material.dispose(); }); this.axes.clear();
    const t = L * 0.02;
    for (let x = 0; x <= L; x += L / 4) { e([x, 0, 0], [x, -t, 0]); this.axes.add(this.label(String(x0 + x), x, -3.5 * t, 0)); }
    for (let r = 0; r <= L; r += L / 4) { e([0, L - r, 0], [-t, L - r, 0]); this.axes.add(this.label(String(y0 + r), -6 * t, L - r, 0)); }
    for (let l = 0; l < D; l += 8) { e([0, 0, l * f], [-t, -t, l * f]); this.axes.add(this.label(String(l), -3.5 * t, -3.5 * t, l * f)); }
    this.axes.add(this.label('x (px)', L / 2, -8 * t, 0), this.label('y (px)', -12 * t, L / 2, 0), this.label('layer', -8 * t, -8 * t, z / 2));
    this.box.geometry.setAttribute('position', new THREE.Float32BufferAttribute(p, 3));
    this.controls.target.set(L / 2, L / 2, z / 2);
  }

  // Text sprite for a tick.
  label(text, x, y, z) {
    const c = document.createElement('canvas'); c.width = 256; c.height = 64;
    const g = c.getContext('2d'); g.fillStyle = '#ccc'; g.font = '34px sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText(text, 128, 32);
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false }));
    sp.position.set(x, y, z); sp.scale.set(this.L * 0.16, this.L * 0.04, 1); return sp;
  }

  // A voxel cloud of the values `raw` (D x L x L): { geometry, ge, N }, see sortVoxels.  Slow (all voxels are sorted).
  buildCloud(raw, L) {
    const { pos, val, ge, N } = sortVoxels(raw, this.D, L);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geometry.setAttribute('val', new THREE.BufferAttribute(val, 1, true));
    return { geometry, ge, N };
  }

  // Remember a cloud under `id`; only the last `keep` stay on the GPU.
  keepCloud(id, cloud, keep) {
    this.clouds.set(id, cloud);
    if (this.clouds.size > keep) { const k = this.clouds.keys().next().value; this.clouds.get(k).geometry.dispose(); this.clouds.delete(k); }
  }

  clearClouds() { for (const c of this.clouds.values()) c.geometry.dispose(); this.clouds.clear(); }

  showCloud(cloud) { this.cloud = cloud; this.points.geometry = cloud.geometry; }

  // Hide the voxels below T (0-255) of the shown cloud; returns how many stay.
  setThreshold(T) {
    this.uniforms.uT.value = T / 255; this.points.geometry.setDrawRange(0, this.cloud.ge[T]);
    return this.cloud.ge[T];
  }

  // Per-layer levels (0-255) above which a voxel is an event (index.json q95 of the volume).
  setEventLevels(q) { for (let z = 0; z < MAX_LAYERS; z++) this.uniforms.uQ.value[z] = (q[z] ?? 255) / 255; }

  setLayerRange(lo, hi) { this.uniforms.uZlo.value = lo; this.uniforms.uZhi.value = hi; }

  setPointSize(px) { this.uniforms.uSize.value = px * (devicePixelRatio || 1); }

  setFilter(name, on) { this.uniforms[FILTERS[name]].value = on ? 1 : 0; }

  setLayerVisible(name, on) { this.layers[name].visible = on; }
}
