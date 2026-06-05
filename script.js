/**
 * OBJECT DRAW — Holographic Hand-Tracking Drawing Studio
 * script.js  |  ES6 Module
 *
 * Architecture:
 *  - Three.js       → 3D rendering, bloom post-processing
 *  - MediaPipe Hands → Real-time hand landmark detection
 *  - Custom Engine  → Gesture recognition, drawing modes, AI smoothing
 */

// ═══════════════════════════════════════════════════
// 1. THREE.JS SCENE SETUP
// ═══════════════════════════════════════════════════

const container = document.getElementById('canvas-container');
const WIDTH  = window.innerWidth;
const HEIGHT = window.innerHeight;

/* Renderer */
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(WIDTH, HEIGHT);
renderer.shadowMap.enabled = true;
renderer.setClearColor(0x020408, 1);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.2;
container.appendChild(renderer.domElement);

/* Scene */
const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x020408, 0.035);

/* Camera */
const camera = new THREE.PerspectiveCamera(60, WIDTH / HEIGHT, 0.1, 500);
camera.position.set(0, 0, 14);

/* Ambient + dynamic hand light */
const ambientLight = new THREE.AmbientLight(0x0a1020, 1);
scene.add(ambientLight);

const handLight = new THREE.PointLight(0x00f5ff, 0, 30);
handLight.castShadow = false;
scene.add(handLight);

const handLight2 = new THREE.PointLight(0xff00ff, 0, 20);
scene.add(handLight2);

// ── STAR FIELD BACKGROUND ──
(function buildStarField() {
  const geo = new THREE.BufferGeometry();
  const count = 2000;
  const pos = new Float32Array(count * 3);
  for (let i = 0; i < count * 3; i++) pos[i] = (Math.random() - 0.5) * 300;
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const mat = new THREE.PointsMaterial({
    color: 0x4488bb, size: 0.15, sizeAttenuation: true, transparent: true, opacity: 0.6
  });
  scene.add(new THREE.Points(geo, mat));
})();

// ── GRID FLOOR ──
(function buildGrid() {
  const gridHelper = new THREE.GridHelper(60, 40, 0x001a2e, 0x001a2e);
  gridHelper.position.y = -8;
  gridHelper.material.opacity = 0.5;
  gridHelper.material.transparent = true;
  scene.add(gridHelper);
})();

// ═══════════════════════════════════════════════════
// 2. SIMPLE BLOOM EMULATION (no EffectComposer needed)
//    We layer a second low-res render with additive blending
// ═══════════════════════════════════════════════════

/* 
  We achieve bloom by rendering emissive materials with high emissiveIntensity
  and using additive blending on line/particle geometry.
  A canvas2D layer provides the soft glow halo.
*/
const glowCanvas = document.createElement('canvas');
glowCanvas.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:2;';
document.body.appendChild(glowCanvas);
const glowCtx = glowCanvas.getContext('2d');

function resizeGlowCanvas() {
  glowCanvas.width  = window.innerWidth;
  glowCanvas.height = window.innerHeight;
}
resizeGlowCanvas();

// ═══════════════════════════════════════════════════
// 3. STATE
// ═══════════════════════════════════════════════════

const state = {
  cameraActive:  false,
  isDrawing:     false,
  isPaused:      false,
  currentMode:   'line',       // line | particle | ribbon | shape
  currentColor:  '#00f5ff',
  brushSize:     3,
  glowIntensity: 0.8,
  audioActive:   false,

  // Smoothed finger position (world coords)
  fingerWorld:   new THREE.Vector3(),
  prevFinger:    new THREE.Vector3(),

  // Raw normalized landmark (0..1)
  rawX: 0.5, rawY: 0.5, rawZ: 0,

  // History buffer for AI smoothing (exponential weighted average)
  posHistory:    [],
  historyLen:    20,   // was 8 — more frames = smoother cursor

  // Lerp target — fingerWorld moves toward this slowly each frame
  lerpTarget:    new THREE.Vector3(),
  lerpSpeed:     0.12, // 0.0 = frozen, 1.0 = instant — lower = smoother

  // Minimum movement threshold — ignore tiny jitter (world units)
  minMoveDist:   0.08,

  // Per-mode buffers
  currentLine:   null,   // THREE.Line being built
  currentPoints: [],     // raw points for current stroke
  ribbonPoints:  [],

  // All scene objects (for stats, clear, export)
  drawnObjects: [],

  // Gesture cooldown
  gestureCooldown: 0,
  lastGesture:     '',

  // Audio analyser
  analyser: null,
  audioData: null,
  audioGain: 1,

  // Color cycle index
  colorIndex: 0,

  // FPS tracking
  fpsFrames: 0,
  fpsLast: performance.now(),
  fps: 0,

  // Particle pool
  particlePool: [],
};

const COLORS = ['#00f5ff','#ff00ff','#7fff00','#ff6600','#ffffff','#ff2d78'];

// ═══════════════════════════════════════════════════
// 4. SMOOTHING / AI MOTION PREDICTION
// ═══════════════════════════════════════════════════

/**
 * Exponential moving average — heavy smoothing.
 * historyLen=20 gives very stable, slow cursor.
 */
function smoothPosition(newX, newY, newZ) {
  const h = state.posHistory;
  h.push({ x: newX, y: newY, z: newZ });
  if (h.length > state.historyLen) h.shift();

  // Lower base = older frames matter more = smoother but slower
  let wx = 0, wy = 0, wz = 0, wTotal = 0;
  for (let i = 0; i < h.length; i++) {
    const w = Math.pow(1.25, i); // was 1.6 — reduced for heavier smoothing
    wx += h[i].x * w;
    wy += h[i].y * w;
    wz += h[i].z * w;
    wTotal += w;
  }
  return { x: wx / wTotal, y: wy / wTotal, z: wz / wTotal };
}

/**
 * Motion prediction DISABLED — was causing overshoot & jagged lines.
 * Just return smoothed position as-is.
 */
function predictPosition(smoothed) {
  return smoothed; // no extrapolation
}

/** Convert normalized hand coords → Three.js world coords */
function handToWorld(nx, ny, nz) {
  const worldX = -(nx - 0.5) * 22;
  const worldY = -(ny - 0.5) * 13;
  const worldZ =  nz * 10;
  return new THREE.Vector3(worldX, worldY, worldZ);
}

// ═══════════════════════════════════════════════════
// 5. GESTURE RECOGNITION
// ═══════════════════════════════════════════════════

const Gesture = {
  NONE:       'NONE',
  DRAWING:    'DRAWING',   // index finger extended, others curled
  PINCH:      'PINCH',     // index + thumb close
  OPEN_PALM:  'OPEN PALM', // all fingers extended
  FIST:       'FIST',      // all curled
  PEACE:      'PEACE',     // index + middle extended
};

/** Euclidean distance between two landmarks */
function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

/** Check if a finger is extended (tip above pip joint in y) */
function isFingerExtended(tip, pip) {
  return tip.y < pip.y - 0.03; // lower y = higher on screen
}

function recognizeGesture(lm) {
  if (!lm || lm.length < 21) return Gesture.NONE;

  // Landmark indices (MediaPipe Hands)
  // 4=thumb tip, 8=index tip, 12=middle tip, 16=ring tip, 20=pinky tip
  // 6=index pip, 10=mid pip, 14=ring pip, 18=pinky pip
  // 2=thumb ip

  const thumbTip  = lm[4];
  const indexTip  = lm[8];
  const midTip    = lm[12];
  const ringTip   = lm[16];
  const pinkyTip  = lm[20];
  const indexPip  = lm[6];
  const midPip    = lm[10];
  const ringPip   = lm[14];
  const pinkyPip  = lm[18];
  const wrist     = lm[0];

  const idxExt   = isFingerExtended(indexTip, indexPip);
  const midExt   = isFingerExtended(midTip,   midPip);
  const ringExt  = isFingerExtended(ringTip,  ringPip);
  const pinkyExt = isFingerExtended(pinkyTip, pinkyPip);

  // Pinch: thumb ↔ index very close
  const pinchDist = dist(thumbTip, indexTip);
  if (pinchDist < 0.06) return Gesture.PINCH;

  // Fist: all curled
  if (!idxExt && !midExt && !ringExt && !pinkyExt) return Gesture.FIST;

  // Open palm: all extended
  if (idxExt && midExt && ringExt && pinkyExt) return Gesture.OPEN_PALM;

  // Peace: index + middle, others curled
  if (idxExt && midExt && !ringExt && !pinkyExt) return Gesture.PEACE;

  // Drawing: only index extended
  if (idxExt && !midExt && !ringExt && !pinkyExt) return Gesture.DRAWING;

  return Gesture.NONE;
}

// ═══════════════════════════════════════════════════
// 6. DRAWING ENGINE
// ═══════════════════════════════════════════════════

function hexToThreeColor(hex) {
  return new THREE.Color(hex);
}

function makeTubeMaterial(color, glowIntensity) {
  return new THREE.MeshStandardMaterial({
    color: new THREE.Color(color),
    emissive: new THREE.Color(color),
    emissiveIntensity: glowIntensity * 3,
    metalness: 0.1,
    roughness: 0.3,
    transparent: true,
    opacity: 0.92,
  });
}

// ─── LINE MODE ───
function startLine(pos) {
  state.currentPoints = [pos.clone()];
  // Create a line with BufferGeometry (we'll update as points are added)
  const geo = new THREE.BufferGeometry();
  const mat = new THREE.LineBasicMaterial({
    color: new THREE.Color(state.currentColor),
    linewidth: 2,
    transparent: true,
    opacity: 0.95,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const line = new THREE.Line(geo, mat);
  scene.add(line);
  state.currentLine = line;
  state.drawnObjects.push(line);
}

function updateLine(pos) {
  if (!state.currentLine || state.currentPoints.length === 0) return;

  // Only add point if moved enough — prevents jitter noise
  const last = state.currentPoints[state.currentPoints.length - 1];
  if (last && pos.distanceTo(last) < state.minMoveDist) return;

  state.currentPoints.push(pos.clone());

  // Keep max 600 points per stroke for performance
  if (state.currentPoints.length > 600) state.currentPoints.shift();

  const geo = new THREE.BufferGeometry().setFromPoints(state.currentPoints);
  state.currentLine.geometry.dispose();
  state.currentLine.geometry = geo;
}

function endLine() {
  if (state.currentPoints.length < 2) {
    if (state.currentLine) {
      scene.remove(state.currentLine);
      state.drawnObjects.pop();
    }
  }
  state.currentLine = null;
  state.currentPoints = [];
}

// ─── PARTICLE MODE ───
function spawnParticle(pos) {
  const count = Math.floor(state.brushSize * 3 + 5);
  const geo = new THREE.BufferGeometry();
  const positions = new Float32Array(count * 3);
  const colors    = new Float32Array(count * 3);
  const sizes     = new Float32Array(count);
  const vel       = [];

  const col = new THREE.Color(state.currentColor);

  for (let i = 0; i < count; i++) {
    positions[i*3]   = pos.x;
    positions[i*3+1] = pos.y;
    positions[i*3+2] = pos.z;
    colors[i*3]   = col.r;
    colors[i*3+1] = col.g;
    colors[i*3+2] = col.b;
    sizes[i] = Math.random() * state.brushSize * 0.4 + 0.05;
    vel.push(new THREE.Vector3(
      (Math.random()-0.5) * 0.12,
      (Math.random()-0.5) * 0.12 + 0.04,
      (Math.random()-0.5) * 0.12,
    ));
  }

  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('color',    new THREE.BufferAttribute(colors,    3));
  geo.setAttribute('size',     new THREE.BufferAttribute(sizes,     1));

  const mat = new THREE.PointsMaterial({
    size: state.brushSize * 0.12,
    vertexColors: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    transparent: true,
    opacity: 0.9,
    sizeAttenuation: true,
  });

  const ps = new THREE.Points(geo, mat);
  ps.userData = { vel, life: 1.0, maxLife: 1.5 + Math.random() };
  scene.add(ps);
  state.drawnObjects.push(ps);
  state.particlePool.push(ps);
}

function tickParticles(dt) {
  for (let i = state.particlePool.length - 1; i >= 0; i--) {
    const ps = state.particlePool[i];
    if (!ps.userData.vel) continue;

    ps.userData.life += dt;
    const t = ps.userData.life / ps.userData.maxLife;
    if (t > 1) {
      // Don't remove (keep as permanent art), just stop moving
      ps.userData.vel = null;
      state.particlePool.splice(i, 1);
      continue;
    }

    const pos = ps.geometry.attributes.position.array;
    const vel = ps.userData.vel;
    for (let j = 0; j < vel.length; j++) {
      vel[j].y -= 0.001; // gravity
      pos[j*3]   += vel[j].x;
      pos[j*3+1] += vel[j].y;
      pos[j*3+2] += vel[j].z;
    }
    ps.geometry.attributes.position.needsUpdate = true;
    ps.material.opacity = 0.9 - t * 0.5;
  }
}

// ─── RIBBON MODE ───
let ribbonAccum = 0;
let ribbonStrip = null;

function initRibbon() {
  state.ribbonPoints = [];
  ribbonStrip = null;
}

function updateRibbon(pos, dt) {
  // Only add point if moved enough
  const last = state.ribbonPoints[state.ribbonPoints.length - 1];
  if (last && pos.distanceTo(last) < state.minMoveDist) return;

  state.ribbonPoints.push(pos.clone());
  if (state.ribbonPoints.length < 4) return;
  if (state.ribbonPoints.length > 400) state.ribbonPoints.shift();

  const pts = state.ribbonPoints;
  const width = state.brushSize * 0.15;
  const positions = [];
  const colors    = [];
  const col = new THREE.Color(state.currentColor);

  for (let i = 0; i < pts.length; i++) {
    const t = i / (pts.length - 1);
    // Perpendicular offset using rough up vector
    let dir = new THREE.Vector3();
    if (i < pts.length - 1) dir.subVectors(pts[i+1], pts[i]).normalize();
    else dir.subVectors(pts[i], pts[i-1]).normalize();

    const up = new THREE.Vector3(0,1,0);
    const perp = new THREE.Vector3().crossVectors(dir, up).normalize().multiplyScalar(width);

    const a = pts[i].clone().add(perp);
    const b = pts[i].clone().sub(perp);

    positions.push(a.x, a.y, a.z, b.x, b.y, b.z);
    const alpha = 0.6 + 0.4 * Math.sin(t * Math.PI);
    colors.push(col.r*alpha, col.g*alpha, col.b*alpha,
                col.r*alpha, col.g*alpha, col.b*alpha);
  }

  if (ribbonStrip) {
    scene.remove(ribbonStrip);
    const idx = state.drawnObjects.indexOf(ribbonStrip);
    if (idx > -1) state.drawnObjects.splice(idx, 1);
    ribbonStrip.geometry.dispose();
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(positions), 3));
  geo.setAttribute('color',    new THREE.BufferAttribute(new Float32Array(colors),    3));

  const mat = new THREE.MeshBasicMaterial({
    vertexColors: true,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    transparent: true,
    opacity: 0.85,
  });

  ribbonStrip = new THREE.Mesh(geo, mat);
  scene.add(ribbonStrip);
  state.drawnObjects.push(ribbonStrip);
}

// ─── 3D SHAPE MODE ───
const shapeTypes = ['sphere', 'box', 'tetra', 'torus', 'cone'];
let shapeTypeIdx = 0;
let lastShapePos = null;
const SHAPE_MIN_DIST = 1.5;

function spawnShape(pos) {
  if (lastShapePos && pos.distanceTo(lastShapePos) < SHAPE_MIN_DIST) return;
  lastShapePos = pos.clone();

  const type = shapeTypes[shapeTypeIdx++ % shapeTypes.length];
  let geo;
  const s = state.brushSize * 0.15 + 0.3;

  switch (type) {
    case 'sphere': geo = new THREE.IcosahedronGeometry(s, 1); break;
    case 'box':    geo = new THREE.BoxGeometry(s, s, s); break;
    case 'tetra':  geo = new THREE.TetrahedronGeometry(s); break;
    case 'torus':  geo = new THREE.TorusGeometry(s, s*0.35, 6, 12); break;
    case 'cone':   geo = new THREE.ConeGeometry(s, s*2, 6); break;
    default:       geo = new THREE.SphereGeometry(s, 6, 6); break;
  }

  const wireGeo = new THREE.WireframeGeometry(geo);
  const mat = new THREE.LineBasicMaterial({
    color: new THREE.Color(state.currentColor),
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    transparent: true,
    opacity: 0.8,
  });
  const mesh = new THREE.LineSegments(wireGeo, mat);
  mesh.position.copy(pos);
  mesh.userData.rotSpeed = new THREE.Vector3(
    (Math.random()-0.5)*0.02,
    (Math.random()-0.5)*0.02,
    (Math.random()-0.5)*0.02,
  );
  scene.add(mesh);
  state.drawnObjects.push(mesh);
}

function tickShapes(dt) {
  state.drawnObjects.forEach(obj => {
    if (obj.userData.rotSpeed) {
      const r = obj.userData.rotSpeed;
      obj.rotation.x += r.x;
      obj.rotation.y += r.y;
      obj.rotation.z += r.z;
    }
  });
}

// ═══════════════════════════════════════════════════
// 7. MOTION TRAIL (Canvas2D glow halo)
// ═══════════════════════════════════════════════════

let trailPoints = [];
const MAX_TRAIL = 25;

function addTrailPoint(sx, sy, color) {
  trailPoints.push({ x: sx, y: sy, color, age: 0 });
  if (trailPoints.length > MAX_TRAIL) trailPoints.shift();
}

function drawGlowTrail() {
  glowCtx.clearRect(0, 0, glowCanvas.width, glowCanvas.height);
  if (trailPoints.length < 2) return;

  for (let i = 1; i < trailPoints.length; i++) {
    const prev = trailPoints[i-1];
    const curr = trailPoints[i];
    const alpha = (i / trailPoints.length) * state.glowIntensity * 0.7;
    const radius = state.brushSize * 4 * (i / trailPoints.length);

    const grad = glowCtx.createRadialGradient(curr.x, curr.y, 0, curr.x, curr.y, radius);
    grad.addColorStop(0, curr.color.replace(')', `,${alpha})`).replace('rgb','rgba'));
    grad.addColorStop(1, 'transparent');

    glowCtx.beginPath();
    glowCtx.moveTo(prev.x, prev.y);
    glowCtx.lineTo(curr.x, curr.y);
    glowCtx.strokeStyle = curr.color;
    glowCtx.lineWidth = state.brushSize * 2 * (i / trailPoints.length);
    glowCtx.globalAlpha = alpha * 0.6;
    glowCtx.shadowColor  = curr.color;
    glowCtx.shadowBlur   = 20 * state.glowIntensity;
    glowCtx.stroke();
  }
  glowCtx.globalAlpha = 1;
  glowCtx.shadowBlur  = 0;

  // Age & fade
  trailPoints = trailPoints.filter(p => (p.age += 0.05) < 1.5);
}

// ═══════════════════════════════════════════════════
// 8. MEDIAPIPE HANDS INTEGRATION
// ═══════════════════════════════════════════════════

const videoEl = document.getElementById('webcam');
let handsModel = null;
let mpCamera    = null;

// ═══════════════════════════════════════════════════
// FACE PREVIEW — setup
// ═══════════════════════════════════════════════════
const faceVideoEl   = document.getElementById('face-video');
const faceOverlay   = document.getElementById('face-overlay');
const faceOvCtx     = faceOverlay.getContext('2d');
const faceStatusEl  = document.getElementById('face-status');
const facePreviewEl = document.getElementById('face-preview');
const faceToggleBtn = document.getElementById('face-preview-toggle');
const facePreviewDot= document.querySelector('.face-preview-dot');

// Toggle collapse
faceToggleBtn.addEventListener('click', () => {
  facePreviewEl.classList.toggle('collapsed');
  faceToggleBtn.textContent = facePreviewEl.classList.contains('collapsed') ? '⊞' : '⊠';
});

// Make widget draggable
(function makeDraggable() {
  const el = facePreviewEl;
  let isDragging = false, startX, startY, origRight, origBottom;

  el.querySelector('.face-preview-header').addEventListener('mousedown', (e) => {
    if (e.target === faceToggleBtn) return;
    isDragging = true;
    startX = e.clientX;
    startY = e.clientY;
    const rect = el.getBoundingClientRect();
    origRight  = window.innerWidth  - rect.right;
    origBottom = window.innerHeight - rect.bottom;
    el.style.transition = 'none';
    e.preventDefault();
  });
  document.addEventListener('mousemove', (e) => {
    if (!isDragging) return;
    const dx = e.clientX - startX;
    const dy = e.clientY - startY;
    el.style.right  = Math.max(0, origRight  - dx) + 'px';
    el.style.bottom = Math.max(0, origBottom - dy) + 'px';
  });
  document.addEventListener('mouseup', () => {
    isDragging = false;
    el.style.transition = '';
  });
})();

/** Resize the overlay canvas to match displayed size */
function resizeFaceOverlay() {
  const rect = faceOverlay.getBoundingClientRect();
  faceOverlay.width  = rect.width  || 190;
  faceOverlay.height = rect.height || 142;
}

/**
 * Draw hand landmarks on the small face-preview overlay canvas.
 * landmarks are in [0..1] normalized coords.
 */
function drawFaceLandmarks(landmarks) {
  resizeFaceOverlay();
  faceOvCtx.clearRect(0, 0, faceOverlay.width, faceOverlay.height);
  if (!landmarks || landmarks.length === 0) return;

  const W = faceOverlay.width;
  const H = faceOverlay.height;
  const lm = landmarks;

  // MediaPipe hand connections
  const connections = [
    [0,1],[1,2],[2,3],[3,4],         // thumb
    [0,5],[5,6],[6,7],[7,8],         // index
    [5,9],[9,10],[10,11],[11,12],    // middle
    [9,13],[13,14],[14,15],[15,16],  // ring
    [13,17],[17,18],[18,19],[19,20], // pinky
    [0,17]                           // palm base
  ];

  // Flip X to match mirrored video
  const px = (l) => (1 - l.x) * W;
  const py = (l) => l.y * H;

  // Draw connections
  faceOvCtx.strokeStyle = state.currentColor;
  faceOvCtx.lineWidth   = 1;
  faceOvCtx.globalAlpha = 0.65;
  faceOvCtx.shadowColor = state.currentColor;
  faceOvCtx.shadowBlur  = 4;

  connections.forEach(([a, b]) => {
    if (!lm[a] || !lm[b]) return;
    faceOvCtx.beginPath();
    faceOvCtx.moveTo(px(lm[a]), py(lm[a]));
    faceOvCtx.lineTo(px(lm[b]), py(lm[b]));
    faceOvCtx.stroke();
  });

  // Draw landmark dots
  faceOvCtx.shadowBlur = 6;
  lm.forEach((l, i) => {
    const isTip = [4,8,12,16,20].includes(i);
    faceOvCtx.beginPath();
    faceOvCtx.arc(px(l), py(l), isTip ? 3 : 1.5, 0, Math.PI * 2);
    faceOvCtx.fillStyle = isTip ? '#ffffff' : state.currentColor;
    faceOvCtx.globalAlpha = isTip ? 0.95 : 0.7;
    faceOvCtx.fill();
  });

  faceOvCtx.globalAlpha = 1;
  faceOvCtx.shadowBlur  = 0;
}

async function startCamera() {
  toast('Requesting camera access…');

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
      audio: false,
    });
    videoEl.srcObject = stream;
    await videoEl.play();

    // ── Wire the SAME stream to face preview video ──
    faceVideoEl.srcObject = stream;
    await faceVideoEl.play();
    faceVideoEl.classList.add('active');
    faceStatusEl.textContent = 'TRACKING';
    facePreviewDot.classList.remove('offline');
    resizeFaceOverlay();

  } catch (e) {
    toast('⚠ Camera access denied. Please allow camera permission.');
    return;
  }

  toast('Loading hand tracking model…');

  // MediaPipe Hands
  handsModel = new Hands({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
  });
  handsModel.setOptions({
    maxNumHands: 1,
    modelComplexity: 1,
    minDetectionConfidence: 0.7,
    minTrackingConfidence:  0.6,
  });
  handsModel.onResults(onHandResults);

  // Use Camera helper for frame pumping
  mpCamera = new Camera(videoEl, {
    onFrame: async () => {
      if (handsModel) await handsModel.send({ image: videoEl });
    },
    width: 640, height: 480,
  });
  mpCamera.start();

  state.cameraActive = true;
  document.getElementById('tracking-status').classList.add('active');
  document.getElementById('status-text').textContent = 'TRACKING';
  document.getElementById('btn-camera').innerHTML = `<span class="btn-icon">◉</span><span>CAMERA ON</span>`;
  toast('✓ Hand tracking active! Show your hand to the camera.');
}

// ─── MediaPipe Callback ───
function onHandResults(results) {
  if (!results.multiHandLandmarks || results.multiHandLandmarks.length === 0) {
    // No hand detected
    updateGestureHUD(Gesture.NONE, null);
    handLight.intensity  = 0;
    handLight2.intensity = 0;
    if (state.isDrawing) {
      endCurrentStroke();
      state.isDrawing = false;
    }
    document.getElementById('stat-confidence').textContent = '--';
    faceStatusEl.textContent = 'SCANNING…';
    drawFaceLandmarks(null);
    return;
  }
  faceStatusEl.textContent = 'HAND DETECTED';

  const lm = results.multiHandLandmarks[0];

  // Draw hand skeleton on face preview overlay
  drawFaceLandmarks(lm);

  // Confidence from world landmarks score (approximated)
  const score = results.multiHandedness?.[0]?.score ?? 0;
  document.getElementById('stat-confidence').textContent = `${Math.round(score * 100)}%`;

  // Index fingertip = lm[8]
  const tip = lm[8];
  const rawX = tip.x;
  const rawY = tip.y;
  const rawZ = tip.z ?? 0;

  state.rawX = rawX;
  state.rawY = rawY;
  state.rawZ = rawZ;

  // ── AI SMOOTHING ──
  const smoothed = smoothPosition(rawX, rawY, rawZ);
  const predicted = predictPosition(smoothed);

  // Set lerp TARGET (actual drawing happens in render loop via lerp)
  const worldPos = handToWorld(predicted.x, predicted.y, predicted.z);
  state.lerpTarget.copy(worldPos);

  // Screen coords for glow trail (use raw for responsive cursor feel)
  const screenX = (1 - rawX) * window.innerWidth;
  const screenY = rawY * window.innerHeight;

  // Update dynamic lights at lerp position
  handLight.position.copy(state.fingerWorld);
  handLight2.position.copy(state.fingerWorld);
  handLight.intensity  = 2.5 * state.glowIntensity;
  handLight2.intensity = 1.2 * state.glowIntensity;
  handLight.color.set(state.currentColor);

  // Update depth stat
  document.getElementById('stat-depth').textContent = (rawZ * -10).toFixed(1) + 'm';

  // Update cursor position
  updateCursor(screenX, screenY);

  // ── GESTURE ──
  const gesture = recognizeGesture(lm);
  // Pass LERPED position to drawing (smooth), raw screen for trail
  handleGesture(gesture, state.fingerWorld, screenX, screenY);
  updateGestureHUD(gesture, lm);

  updateStats();
}

// ═══════════════════════════════════════════════════
// 9. GESTURE HANDLING
// ═══════════════════════════════════════════════════

function handleGesture(gesture, worldPos, sx, sy) {
  const now = performance.now();
  if (state.gestureCooldown > now) return;

  switch (gesture) {
    case Gesture.DRAWING:
      if (!state.isPaused) {
        if (!state.isDrawing) {
          startCurrentStroke(worldPos);
          state.isDrawing = true;
        } else {
          continueCurrentStroke(worldPos, sx, sy);
        }
      }
      break;

    case Gesture.FIST:
      if (state.isDrawing) {
        endCurrentStroke();
        state.isDrawing = false;
      }
      state.isPaused = true;
      break;

    case Gesture.PINCH:
      if (state.lastGesture !== Gesture.PINCH) {
        // Cycle color
        state.colorIndex = (state.colorIndex + 1) % COLORS.length;
        state.currentColor = COLORS[state.colorIndex];
        updateColorUI();
        toast(`Color: ${state.currentColor}`);
        state.gestureCooldown = now + 700;
      }
      if (state.isDrawing) { endCurrentStroke(); state.isDrawing = false; }
      state.isPaused = false;
      break;

    case Gesture.OPEN_PALM:
      if (state.lastGesture !== Gesture.OPEN_PALM) {
        clearScene();
        toast('Scene cleared ✓');
        state.gestureCooldown = now + 1200;
      }
      if (state.isDrawing) { endCurrentStroke(); state.isDrawing = false; }
      state.isPaused = false;
      break;

    case Gesture.PEACE:
      if (state.lastGesture !== Gesture.PEACE) {
        cycleMode();
        toast(`Mode: ${state.currentMode.toUpperCase()}`);
        state.gestureCooldown = now + 800;
      }
      if (state.isDrawing) { endCurrentStroke(); state.isDrawing = false; }
      state.isPaused = false;
      break;

    case Gesture.NONE:
      if (state.isDrawing) {
        endCurrentStroke();
        state.isDrawing = false;
      }
      state.isPaused = false;
      break;
  }

  state.lastGesture = gesture;

  // Add glow trail when drawing
  if (gesture === Gesture.DRAWING && !state.isPaused) {
    addTrailPoint(sx, sy, state.currentColor);
  }
}

// ─── Per-mode stroke dispatchers ───
function startCurrentStroke(pos) {
  switch (state.currentMode) {
    case 'line':     startLine(pos); break;
    case 'ribbon':   initRibbon(); break;
    case 'particle': break; // no stroke start needed
    case 'shape':    break;
  }
}

function continueCurrentStroke(pos, sx, sy) {
  switch (state.currentMode) {
    case 'line':     updateLine(pos); break;
    case 'ribbon':   updateRibbon(pos); break;
    case 'particle': spawnParticle(pos); break;
    case 'shape':    spawnShape(pos); break;
  }
}

function endCurrentStroke() {
  switch (state.currentMode) {
    case 'line':   endLine(); break;
    case 'ribbon': ribbonStrip = null; state.ribbonPoints = []; break;
  }
}

// ═══════════════════════════════════════════════════
// 10. UI HELPERS
// ═══════════════════════════════════════════════════

function updateGestureHUD(gesture, lm) {
  const icons  = {
    [Gesture.DRAWING]:   '☝',
    [Gesture.PINCH]:     '🤏',
    [Gesture.OPEN_PALM]: '✋',
    [Gesture.FIST]:      '✊',
    [Gesture.PEACE]:     '✌',
    [Gesture.NONE]:      '·',
  };
  const labels = {
    [Gesture.DRAWING]:   'DRAWING',
    [Gesture.PINCH]:     'COLOR CHANGE',
    [Gesture.OPEN_PALM]: 'CLEAR SCENE',
    [Gesture.FIST]:      'PAUSED',
    [Gesture.PEACE]:     'NEXT MODE',
    [Gesture.NONE]:      'READY',
  };
  document.getElementById('gesture-display').textContent = icons[gesture] || '·';
  document.getElementById('gesture-label').textContent   = labels[gesture] || 'READY';
}

function updateCursor(x, y) {
  const dot  = document.getElementById('cursor-dot');
  const ring = document.getElementById('cursor-ring');
  dot.style.left  = x + 'px';
  dot.style.top   = y + 'px';
  ring.style.left = x + 'px';
  ring.style.top  = y + 'px';
  dot.style.background = state.currentColor;
  dot.style.boxShadow  = `0 0 12px ${state.currentColor}, 0 0 24px ${state.currentColor}`;
}

function updateColorUI() {
  const swatches = document.querySelectorAll('.color-swatch');
  swatches.forEach(sw => {
    sw.classList.toggle('active', sw.dataset.color === state.currentColor);
  });
  // Update Three.js line color if currently drawing
  if (state.currentLine) {
    state.currentLine.material.color.set(state.currentColor);
  }
}

function cycleMode() {
  const modes = ['line','particle','ribbon','shape'];
  const idx   = modes.indexOf(state.currentMode);
  state.currentMode = modes[(idx + 1) % modes.length];
  document.querySelectorAll('.mode-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.mode === state.currentMode);
  });
}

function updateStats() {
  let verts = 0;
  state.drawnObjects.forEach(obj => {
    if (obj.geometry?.attributes?.position) {
      verts += obj.geometry.attributes.position.count;
    }
  });
  document.getElementById('stat-vertices').textContent = verts.toLocaleString();
  document.getElementById('stat-objects').textContent  = state.drawnObjects.length;
}

let toastTimer = null;
function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 2800);
}

function clearScene() {
  state.drawnObjects.forEach(obj => {
    scene.remove(obj);
    obj.geometry?.dispose?.();
    if (Array.isArray(obj.material)) obj.material.forEach(m => m.dispose?.());
    else obj.material?.dispose?.();
  });
  state.drawnObjects = [];
  state.particlePool  = [];
  state.currentLine   = null;
  state.currentPoints = [];
  state.ribbonPoints  = [];
  ribbonStrip = null;
  lastShapePos = null;
  trailPoints  = [];
  updateStats();
}

// ═══════════════════════════════════════════════════
// 11. AUDIO REACTIVE
// ═══════════════════════════════════════════════════

async function toggleAudio() {
  if (state.audioActive) {
    state.audioActive = false;
    state.analyser = null;
    document.getElementById('btn-audio').classList.remove('active-state');
    document.getElementById('btn-audio').querySelector('span:last-child').textContent = 'ENABLE MIC';
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const ctx    = new (window.AudioContext || window.webkitAudioContext)();
    const src    = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 64;
    src.connect(analyser);
    state.analyser  = analyser;
    state.audioData = new Uint8Array(analyser.frequencyBinCount);
    state.audioActive = true;
    document.getElementById('btn-audio').classList.add('active-state');
    document.getElementById('btn-audio').querySelector('span:last-child').textContent = 'MIC ACTIVE';
    toast('♬ Audio reactive mode ON');
  } catch (e) {
    toast('⚠ Microphone access denied');
  }
}

function getAudioGain() {
  if (!state.analyser || !state.audioData) return 1;
  state.analyser.getByteFrequencyData(state.audioData);
  const avg = state.audioData.reduce((a,b) => a+b, 0) / state.audioData.length;
  return 1 + (avg / 255) * 2.5; // 1.0 → 3.5
}

// ═══════════════════════════════════════════════════
// 12. EXPORT
// ═══════════════════════════════════════════════════

function exportPNG() {
  renderer.render(scene, camera);
  const url = renderer.domElement.toDataURL('image/png');
  const a = document.createElement('a');
  a.href = url;
  a.download = `aether-draw-${Date.now()}.png`;
  a.click();
  toast('✓ PNG exported');
}

function exportGLTF() {
  // Minimal GLTF export: encode geometry as a simple JSON representation
  const objects = [];
  state.drawnObjects.forEach((obj, i) => {
    if (!obj.geometry?.attributes?.position) return;
    const pos = Array.from(obj.geometry.attributes.position.array);
    objects.push({ id: i, type: obj.type, positions: pos });
  });
  const blob = new Blob([JSON.stringify({ aetherDraw: true, version: '1.0', objects }, null, 2)], {
    type: 'application/json',
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `aether-draw-${Date.now()}.gltf.json`;
  a.click();
  URL.revokeObjectURL(url);
  toast('✓ GLTF data exported');
}

// ═══════════════════════════════════════════════════
// 13. RENDER LOOP
// ═══════════════════════════════════════════════════

const clock = new THREE.Clock();
let frameCount = 0;

function animate() {
  requestAnimationFrame(animate);
  const dt = clock.getDelta();

  // FPS counter
  frameCount++;
  const now = performance.now();
  if (now - state.fpsLast > 500) {
    state.fps = Math.round(frameCount / ((now - state.fpsLast) / 1000));
    document.getElementById('fps-value').textContent = state.fps;
    frameCount = 0;
    state.fpsLast = now;
  }

  // Audio gain
  if (state.audioActive) state.audioGain = getAudioGain();

  // ── LERP finger position toward target each frame ──
  // This is the key to smooth drawing — position eases toward hand, not snaps
  if (state.cameraActive) {
    state.prevFinger.copy(state.fingerWorld);
    state.fingerWorld.lerp(state.lerpTarget, state.lerpSpeed);
  }

  // Update particle physics
  tickParticles(dt);

  // Update rotating shapes
  tickShapes(dt);

  // Animate hand light intensity pulse
  if (state.cameraActive) {
    const pulse = 1 + Math.sin(now * 0.004) * 0.2;
    handLight.intensity  = state.isDrawing ? 4 * pulse * state.glowIntensity * state.audioGain : 1.5 * state.glowIntensity;
    handLight2.intensity = state.isDrawing ? 2 * pulse * state.glowIntensity : 0.8 * state.glowIntensity;
  }

  // Gentle camera sway
  camera.position.x = Math.sin(now * 0.0003) * 0.5;
  camera.position.y = Math.cos(now * 0.0002) * 0.3;
  camera.lookAt(0, 0, 0);

  // Draw glow trail
  drawGlowTrail();

  // Render
  renderer.render(scene, camera);
}

// ═══════════════════════════════════════════════════
// 14. UI EVENT LISTENERS
// ═══════════════════════════════════════════════════

// Camera button
document.getElementById('btn-camera').addEventListener('click', () => {
  if (!state.cameraActive) startCamera();
});

// Clear
document.getElementById('btn-clear').addEventListener('click', () => {
  clearScene();
  toast('Scene cleared');
});

// Export
document.getElementById('btn-export-png').addEventListener('click', exportPNG);
document.getElementById('btn-export-gltf').addEventListener('click', exportGLTF);

// Audio
document.getElementById('btn-audio').addEventListener('click', toggleAudio);

// Mode buttons
document.querySelectorAll('.mode-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    state.currentMode = btn.dataset.mode;
    document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    if (state.isDrawing) { endCurrentStroke(); state.isDrawing = false; }
    toast(`Mode: ${state.currentMode.toUpperCase()}`);
  });
});

// Color swatches
document.querySelectorAll('.color-swatch').forEach(sw => {
  sw.addEventListener('click', () => {
    state.currentColor = sw.dataset.color;
    updateColorUI();
  });
});

// Brush size
const brushSlider = document.getElementById('brush-size');
brushSlider.addEventListener('input', () => {
  state.brushSize = +brushSlider.value;
  document.getElementById('brush-val').textContent = state.brushSize;
});

// Glow intensity
const glowSlider = document.getElementById('glow-intensity');
glowSlider.addEventListener('input', () => {
  state.glowIntensity = +glowSlider.value / 100;
  document.getElementById('glow-val').textContent = glowSlider.value;
});

// Smoothing speed
const smoothSlider = document.getElementById('smooth-speed');
smoothSlider.addEventListener('input', () => {
  state.lerpSpeed = +smoothSlider.value / 100;
  document.getElementById('smooth-val').textContent = smoothSlider.value;
});

// Mouse cursor tracking (desktop fallback)
document.addEventListener('mousemove', (e) => {
  document.getElementById('cursor-dot').style.left = e.clientX + 'px';
  document.getElementById('cursor-dot').style.top  = e.clientY + 'px';
  document.getElementById('cursor-ring').style.left = e.clientX + 'px';
  document.getElementById('cursor-ring').style.top  = e.clientY + 'px';
});

// Resize
window.addEventListener('resize', () => {
  const W = window.innerWidth, H = window.innerHeight;
  camera.aspect = W / H;
  camera.updateProjectionMatrix();
  renderer.setSize(W, H);
  resizeGlowCanvas();
});

// ═══════════════════════════════════════════════════
// 15. BOOT SEQUENCE
// ═══════════════════════════════════════════════════

const bootMessages = [
  'Initializing neural renderer…',
  'Loading Three.js 3D engine…',
  'Calibrating gesture classifier…',
  'Warming up holographic grid…',
  'Mounting hand tracking module…',
  'System ready — AETHER DRAW v2.0',
];

let bootIdx = 0;
const bootStatusEl = document.getElementById('boot-status');

function cycleBootMessages() {
  if (bootIdx < bootMessages.length) {
    bootStatusEl.textContent = bootMessages[bootIdx++];
    setTimeout(cycleBootMessages, 420);
  }
}
cycleBootMessages();

// Hide boot overlay after 3s
setTimeout(() => {
  document.getElementById('boot-overlay').classList.add('hidden');
  toast('Welcome to AETHER DRAW — Click START CAMERA to begin!');
}, 3000);

// ── Kick off render loop ──
animate();

// Set face preview to offline state initially
facePreviewDot.classList.add('offline');
faceStatusEl.textContent = 'NO SIGNAL';

// ═══════════════════════════════════════════════════
// 16. KEYBOARD SHORTCUTS
// ═══════════════════════════════════════════════════

document.addEventListener('keydown', (e) => {
  switch (e.key) {
    case 'c': case 'C': clearScene(); toast('Scene cleared'); break;
    case '1': state.currentMode = 'line';     updateModeUI(); break;
    case '2': state.currentMode = 'particle'; updateModeUI(); break;
    case '3': state.currentMode = 'ribbon';   updateModeUI(); break;
    case '4': state.currentMode = 'shape';    updateModeUI(); break;
    case 'e': case 'E': exportPNG(); break;
    case ' ': e.preventDefault(); toast('Space: Use camera gestures to draw!'); break;
  }
});

function updateModeUI() {
  document.querySelectorAll('.mode-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.mode === state.currentMode);
  });
  toast(`Mode: ${state.currentMode.toUpperCase()}`);
}

console.log(`
╔══════════════════════════════════╗
║  AETHER DRAW v2.0 — Loaded ✓    ║
║  Three.js + MediaPipe Hands      ║
║  Keyboard: 1-4 modes, C=clear   ║
╚══════════════════════════════════╝
`);
