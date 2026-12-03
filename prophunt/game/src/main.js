import './style.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark';
import { initPhysics, RoomPhysics } from './physics.js';
import { parsePly, cropPly, sourceToGame, sizeToGame } from './ply.js';

const $ = id => document.getElementById(id);
const show = (id, yes = true) => $(id).classList.toggle('hidden', !yes);
let toastTimer;
function toast(message) {
  $('toast').textContent = message;
  $('toast').classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').classList.remove('show'), 4000);
}
function download(name, data, type = 'application/json') {
  const url = URL.createObjectURL(new Blob([data], { type }));
  const a = document.createElement('a'); a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
function readLocal(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
}
let reviews = {}, reviewStorageKey = '';
const state = { playing: false, panel: false, mode: 'explore', thirdPerson: false, morph: null,
  selected: null, target: null, phase: 'menu', time: 90, suspicion: 0, guesses: 0,
  pointerDown: false, dragging: false, loading: true, crop: null, floorOffset: 0 };
const keys = new Set(), templates = new Map(), propViews = [];
const scene = new THREE.Scene(); scene.background = new THREE.Color('#17252a');
const camera = new THREE.PerspectiveCamera(65, innerWidth / innerHeight, .02, 200);
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5)); renderer.setSize(innerWidth, innerHeight);
renderer.domElement.tabIndex = 0;
$('viewport').append(renderer.domElement);
const spark = new SparkRenderer({ renderer }); scene.add(spark);
scene.add(new THREE.HemisphereLight(0xd7ede7, 0x344044, 2.2));
const light = new THREE.DirectionalLight(0xfff1d8, 2); light.position.set(3, 7, 5); scene.add(light);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.dampingFactor = .07;
controls.minDistance = .3; controls.maxDistance = 30;
const roomRoot = new THREE.Group(); scene.add(roomRoot);
const debugRoot = new THREE.Group(); scene.add(debugRoot); debugRoot.visible = false;
const helperRoot = new THREE.Group(); scene.add(helperRoot);
const raycaster = new THREE.Raycaster();
const crosshairNdc = new THREE.Vector2(0, 0);
const selectionBox = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1),
  new THREE.MeshBasicMaterial({ color: 0xc6fa97, wireframe: true, depthTest: false, transparent: true, opacity: .9 }));
selectionBox.renderOrder = 10; selectionBox.visible = false; scene.add(selectionBox);
const highlight = new THREE.BoxHelper(new THREE.Mesh(new THREE.BoxGeometry()), 0xc8ff93);
highlight.visible = false; scene.add(highlight);
const human = new THREE.Group(); scene.add(human);
const humanBody = new THREE.Mesh(new THREE.CapsuleGeometry(.2, .8, 5, 10),
  new THREE.MeshStandardMaterial({ color: 0xc2f493, roughness: .7 }));
human.add(humanBody);
const bot = new THREE.Group(); scene.add(bot); bot.visible = false;
const botBody = new THREE.Mesh(new THREE.CapsuleGeometry(.19, .75, 5, 10),
  new THREE.MeshStandardMaterial({ color: 0xffb27d, roughness: .75 }));
bot.add(botBody);
const botEye = new THREE.Mesh(new THREE.BoxGeometry(.27, .06, .06), new THREE.MeshBasicMaterial({ color: 0x283c36 }));
botEye.position.set(0, .37, -.18); bot.add(botEye);
let manifest, frame, physics, scan, yaw = 0, pitch = 0, skin = null, lastTime = 0, accumulator = 0;
let rawPly = null, sourceIds = null, floorMesh, grid, fpsTime = 0, fpsFrames = 0;
let botTarget = new THREE.Vector3(), botClock = 0, hiddenProp = null;
const forward = new THREE.Vector3(), tmp = new THREE.Vector3(), desiredCamera = new THREE.Vector3();

function frameQuaternion() {
  const b = frame.basis;
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().set(
    ...b[0], 0, ...b[1], 0, ...b[2], 0, 0, 0, 0, 1));
}
function applyFrameToScan() {
  roomRoot.quaternion.copy(frameQuaternion()); roomRoot.scale.setScalar(frame.scale);
  const offset = new THREE.Vector3(...frame.origin).applyQuaternion(roomRoot.quaternion).multiplyScalar(-frame.scale);
  roomRoot.position.copy(offset);
}
async function templateFor(def) {
  if (!templates.has(def.id)) {
    const mesh = new SplatMesh(def.bytes ? { fileBytes: def.bytes } : { url: def.url });
    templates.set(def.id, mesh);
    try { await mesh.initialized; } catch (error) { templates.delete(def.id); throw error; }
  }
  const mesh = templates.get(def.id); await mesh.initialized; return mesh;
}
async function visualFor(def, factor = 1) {
  const template = await templateFor(def);
  const mesh = new SplatMesh({ packedSplats: template.packedSplats });
  await mesh.initialized;
  mesh.quaternion.copy(frameQuaternion()); mesh.scale.setScalar(frame.scale * factor);
  mesh.position.copy(new THREE.Vector3(...def.source_center).applyQuaternion(mesh.quaternion)
    .multiplyScalar(-frame.scale * factor));
  mesh.raycastable = false;
  return mesh;
}
function debugBox(position, half, color = 0x93d8be) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(...half.map(x => 2 * x)),
    new THREE.MeshBasicMaterial({ color, wireframe: true, transparent: true, opacity: .5 }));
  mesh.position.set(...position); debugRoot.add(mesh);
}
async function spawnProp(def, slot = propViews.length) {
  if (propViews.length >= 12) { toast('Twelve movable copies are already in the room.'); return; }
  const rawSize = sizeToGame(def.bounds.size, frame);
  const factor = Math.min(1, 1.15 / Math.max(...rawSize));
  const size = rawSize.map(x => Math.max(.07, x * factor));
  const w = frame.room.width, d = frame.room.depth;
  const x = (slot % 2 ? 1 : -1) * Math.min(w * .22, .85);
  const z = Math.max(-d / 2 + .9, d * .12 - Math.floor(slot / 2) * 1.25);
  const position = [x, size[1] / 2 + .16, z];
  const view = new THREE.Group(); view.add(await visualFor(def, factor)); scene.add(view);
  const body = physics.addProp(`${def.id}_${slot}`, position, size);
  const proxy = new THREE.Mesh(new THREE.BoxGeometry(...size),
    new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false, colorWrite: false }));
  view.add(proxy);
  const outline = new THREE.BoxHelper(proxy, 0xc4fb91); outline.visible = false; scene.add(outline);
  const record = { def, view, proxy, outline, physics: body, factor, size };
  proxy.userData.prop = record; propViews.push(record);
  syncProps(); return record;
}
function syncProps() {
  for (const p of propViews) {
    p.view.position.copy(p.physics.body.translation()); p.view.quaternion.copy(p.physics.body.rotation());
    p.outline.update(); p.outline.visible = $('show-colliders').checked;
  }
}
async function buildRoom() {
  physics?.dispose();
  for (const p of propViews) { scene.remove(p.view, p.outline); }
  propViews.length = 0; state.morph = null;
  if (skin) { scene.remove(skin); skin = null; }
  frame = structuredClone(manifest.frames[$('orientation').value]);
  // Move the common source origin, preserving every object's relation to the room.
  frame.origin = frame.origin.map((v, i) => v + frame.basis[1][i] * state.floorOffset / frame.scale);
  applyFrameToScan();
  physics = new RoomPhysics(frame.room);
  debugRoot.clear(); helperRoot.clear();
  for (const box of physics.solids) debugBox(box.position, box.half);
  floorMesh = new THREE.Mesh(new THREE.PlaneGeometry(frame.room.width, frame.room.depth),
    new THREE.MeshStandardMaterial({ color: 0x31443e, roughness: 1, transparent: true, opacity: .42, side: THREE.DoubleSide }));
  floorMesh.rotation.x = -Math.PI / 2; floorMesh.position.y = -.012; helperRoot.add(floorMesh);
  grid = new THREE.GridHelper(Math.max(frame.room.width, frame.room.depth), 24, 0x587d66, 0x3c5e4e);
  grid.position.y = .005; grid.material.transparent = true; grid.material.opacity = .13; helperRoot.add(grid);
  for (const def of manifest.props.slice(0, 3)) await spawnProp(def);
  camera.position.set(frame.room.width * 1.15, 2.3, frame.room.depth * .7);
  controls.target.set(0, .9, 0); controls.update();
  yaw = 0; pitch = 0; state.selected ??= manifest.props[0];
  $('physics-state').textContent = 'Ready · Rapier'; $('skin-label').textContent = 'Human';
  $('floor-value').textContent = state.floorOffset.toFixed(2);
  updateCrop();
}
function labelFor(def) { return reviews[def.id]?.name || def.displayName || def.id.replace('_', ' '); }
function selectDef(def) {
  state.selected = def;
  $('prop-label').value = labelFor(def); $('prop-reviewed').checked = !!reviews[def.id]?.reviewed;
  show('review-editor'); renderLibrary();
  const center = sourceToGame(def.source_center, frame), size = sizeToGame(def.bounds.size, frame);
  ['x', 'y', 'z'].forEach((k, i) => $(`crop-${k}`).value = center[i].toFixed(3));
  ['w', 'h', 'd'].forEach((k, i) => $(`crop-${k}`).value = size[i].toFixed(3));
  $('crop-name').value = labelFor(def); updateCrop();
}
function renderLibrary() {
  $('prop-library').replaceChildren();
  manifest.props.forEach((def, i) => {
    const card = document.createElement('div'); card.className = `prop-card${state.selected?.id === def.id ? ' selected' : ''}`;
    const swatch = document.createElement('div'); swatch.className = 'prop-swatch'; swatch.textContent = String(i + 1).padStart(2, '0');
    const info = document.createElement('div'); info.className = 'prop-info'; info.tabIndex = 0; info.role = 'button';
    const name = document.createElement('strong'); name.textContent = labelFor(def);
    const meta = document.createElement('span'); meta.textContent = `${def.count.toLocaleString()} Gaussians · ${reviews[def.id]?.reviewed ? 'Reviewed' : 'Candidate'}`;
    info.append(name, meta); info.onclick = () => selectDef(def); info.onkeydown = e => { if (e.key === 'Enter') selectDef(def); };
    const spawn = document.createElement('button'); spawn.className = 'small-button'; spawn.textContent = 'Spawn';
    spawn.onclick = async () => { spawn.disabled = true; try { selectDef(def); await spawnProp(def); toast('Movable copy added. Return to the room to grab or morph.'); } catch (e) { toast(e.message); } finally { spawn.disabled = false; } };
    card.append(swatch, info, spawn); $('prop-library').append(card);
  });
}
function releasePointer() { if (document.pointerLockElement) document.exitPointerLock(); keys.clear(); }
function openPanel(tab = 'props') {
  releasePointer(); state.panel = true; state.playing = false; controls.enabled = true;
  show('workbench'); show('welcome', false); show('crosshair', false); show('touch-controls', false);
  document.querySelectorAll('[data-tab]').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
  document.querySelectorAll('[data-page]').forEach(p => p.classList.toggle('hidden', p.dataset.page !== tab));
  updateCrop();
}
function enter() {
  state.panel = false; state.playing = true; controls.enabled = false;
  show('welcome', false); show('workbench', false); show('crosshair'); show('controls'); show('round-hud'); show('touch-controls');
  selectionBox.visible = false; renderer.domElement.focus();
  if (state.phase === 'menu' || state.phase === 'finished') startRound();
  const promise = renderer.domElement.requestPointerLock?.(); promise?.catch?.(() => {});
}
function pause() {
  releasePointer(); state.playing = false; state.panel = false; state.pickPoint = false; controls.enabled = true;
  show('welcome'); show('workbench', false); show('crosshair', false); show('target', false); show('touch-controls', false);
  selectionBox.visible = false;
}
function startRound() {
  state.phase = state.mode === 'hide' ? 'hiding' : 'active'; state.time = state.mode === 'hide' ? 15 : 90;
  state.suspicion = 0; state.guesses = 0; state.thirdPerson = false;
  physics.reset(); state.morph = null; if (skin) skin.visible = false;
  $('skin-label').textContent = 'Human'; botClock = 0;
  hiddenProp = propViews[Math.floor(Math.random() * Math.max(1, propViews.length))] ?? null;
  bot.visible = state.mode === 'hide'; bot.position.set(-frame.room.width * .25, .85, -frame.room.depth * .3);
  botTarget.set(frame.room.width * .25, .85, frame.room.depth * .25);
  show('result', false);
  toast(state.mode === 'seek' ? 'One movable copy hides a player. Look at it and click to inspect.' : state.mode === 'hide' ? 'You have 15 seconds: morph into a prop, find a spot, then keep still.' : 'Explore freely. Look at a movable copy to grab it or morph.');
}
function finish(won, detail) {
  state.phase = 'finished'; state.playing = false; releasePointer();
  $('result-title').textContent = won ? (state.mode === 'seek' ? 'Found you.' : 'Hidden in plain sight.') : 'Spotted.';
  $('result-detail').textContent = detail; show('result'); show('crosshair', false);
  show('touch-controls', false);
}

async function morph() {
  if (state.morph) {
    state.morph = null; if (skin) skin.visible = false; physics.resizePlayer(1.7);
    $('skin-label').textContent = 'Human'; toast('Back to human form.'); return;
  }
  const def = state.target?.def ?? state.selected ?? manifest.props[0];
  if (!def) { toast('Select or extract a prop in the library first.'); return; }
  const rawSize = sizeToGame(def.bounds.size, frame), factor = Math.min(1, 1.1 / Math.max(...rawSize));
  const size = rawSize.map(x => x * factor);
  try {
    const group = new THREE.Group(); group.add(await visualFor(def, factor));
    if (skin) scene.remove(skin); skin = group; scene.add(skin);
    state.morph = def; state.thirdPerson = true; physics.resizePlayer(Math.max(.45, size[1]), Math.min(.28, Math.max(size[0], size[2]) / 2));
    $('skin-label').textContent = labelFor(def); toast(`Morphed into ${labelFor(def)}. V changes the camera.`);
  } catch (e) { toast(`Couldn't load this prop: ${e.message}`); }
}
function grab() {
  if (physics.held) { physics.release(); toast('Prop released.'); return; }
  if (!state.target) { toast('Look at a nearby movable copy first.'); return; }
  physics.grab(state.target.physics); toast('Holding a prop. Q throws it; E drops it.');
}
function throwHeld() {
  if (!physics.held) { toast('Grab a movable copy with E first.'); return; }
  camera.getWorldDirection(forward);
  physics.release({ x: forward.x * 8, y: forward.y * 8 + 2, z: forward.z * 8 });
  toast('Prop thrown.');
}
function inspectTarget() {
  if (state.mode !== 'seek' || state.phase !== 'active') {
    if (state.target) { selectDef(state.target.def); toast(`${labelFor(state.target.def)} selected. E grabs; F morphs.`); }
    return;
  }
  if (!state.target) { toast('Aim at a movable copy within reach.'); return; }
  if (state.target === hiddenProp) finish(true, `You found the hidden player in ${state.guesses + 1} inspection${state.guesses ? 's' : ''}.`);
  else { state.guesses++; state.time = Math.max(0, state.time - 5); toast('Just a prop. Five seconds lost.'); }
}
function updateTarget() {
  if (!state.playing || state.panel) { state.target = null; highlight.visible = false; show('target', false); return; }
  raycaster.setFromCamera(crosshairNdc, camera);
  const hits = raycaster.intersectObjects(propViews.map(p => p.proxy), false);
  const hit = hits.find(h => h.distance < 4.5);
  state.target = hit?.object.userData.prop ?? null;
  highlight.visible = !!state.target;
  if (state.target) {
    highlight.setFromObject(state.target.proxy);
    $('target-name').textContent = labelFor(state.target.def); show('target');
  } else show('target', false);
}
function moveCamera(dt) {
  const p = physics.player.translation();
  const foot = p.y - physics.height / 2;
  human.position.set(p.x, foot + .8, p.z); human.rotation.y = yaw;
  human.visible = state.playing && state.thirdPerson && !state.morph;
  if (skin) { skin.position.set(p.x, foot + physics.height / 2, p.z); skin.rotation.y = yaw; skin.visible = state.playing && state.thirdPerson && !!state.morph; }
  if (!state.playing) { controls.update(); return; }
  const eyeY = foot + (state.morph ? physics.height + .12 : 1.6);
  const target = tmp.set(p.x, eyeY, p.z);
  camera.rotation.order = 'YXZ'; camera.rotation.set(pitch, yaw, 0);
  if (state.thirdPerson) {
    desiredCamera.set(0, .55, 2.5).applyAxisAngle(new THREE.Vector3(0, 1, 0), yaw).add(target);
    desiredCamera.x = THREE.MathUtils.clamp(desiredCamera.x, -frame.room.width / 2 + .1, frame.room.width / 2 - .1);
    desiredCamera.z = THREE.MathUtils.clamp(desiredCamera.z, -frame.room.depth / 2 + .1, frame.room.depth / 2 - .1);
    camera.position.lerp(desiredCamera, 1 - Math.exp(-dt * 10)); camera.lookAt(target);
  } else camera.position.lerp(target, 1 - Math.exp(-dt * 20));
}
function updateRound(dt, moving) {
  if (!state.playing || state.mode === 'explore' || state.phase === 'finished') return;
  state.time -= dt;
  if (state.phase === 'hiding' && state.time <= 0) { state.phase = 'active'; state.time = 60; toast('The practice seeker is searching. Stay disguised and still.'); }
  else if (state.time <= 0) finish(state.mode === 'hide', state.mode === 'hide' ? 'You stayed hidden for the whole search.' : 'Time ran out. Try another round and inspect the movable copies.');
  if (state.mode !== 'hide' || state.phase !== 'active') return;
  const v = tmp.copy(botTarget).sub(bot.position), distance = v.length();
  if (distance < .15) {
    botClock++;
    const corners = [[-.28, -.32], [.28, -.32], [.28, .25], [-.28, .25]];
    const [x, z] = corners[botClock % corners.length]; botTarget.set(x * frame.room.width, .85, z * frame.room.depth);
  } else { v.normalize(); bot.position.addScaledVector(v, dt * .8); bot.rotation.y = Math.atan2(-v.x, -v.z); }
  const player = physics.player.translation();
  const toPlayer = new THREE.Vector3(player.x, .85, player.z).sub(bot.position);
  const inRange = toPlayer.length() < 3.2;
  const facing = new THREE.Vector3(0, 0, -1).applyAxisAngle(new THREE.Vector3(0, 1, 0), bot.rotation.y);
  const inView = facing.dot(toPlayer.normalize()) > .3;
  const exposed = !state.morph || moving;
  const visible = inRange && inView && physics.visible(bot.position, { x: player.x, y: .8, z: player.z });
  state.suspicion = THREE.MathUtils.clamp(state.suspicion + (exposed && visible ? dt * .55 : -dt * .22), 0, 1);
  if (state.suspicion >= 1) finish(false, 'The practice seeker noticed you moving or walking without a disguise. Morph and keep still when watched.');
}
function updateHud(time, delta) {
  fpsFrames++; fpsTime += delta;
  if (fpsTime > .8) { $('fps').textContent = `${Math.round(fpsFrames / fpsTime)} FPS`; fpsTime = 0; fpsFrames = 0; }
  $('role-label').textContent = state.mode === 'explore' ? 'EXPLORE' : state.mode === 'seek' ? 'SEEKER' : state.phase === 'hiding' ? 'FIND A HIDING PLACE' : 'HIDER';
  $('objective').textContent = state.mode === 'explore' ? 'Explore · grab · become a prop' : state.mode === 'seek' ? 'Find the hidden player among the copies' : state.phase === 'hiding' ? 'Morph and find a quiet spot' : 'Stay disguised. Stay still.';
  const seconds = Math.max(0, Math.ceil(state.time));
  $('timer').textContent = state.mode === 'explore' ? 'FREE PLAY' : `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
  $('suspicion').style.width = `${state.suspicion * 100}%`;
  if (Math.floor(time * 4) !== Math.floor((time-delta) * 4)) {
    const p = physics.player.translation();
    $('player-position').textContent = `${p.x.toFixed(2)}, ${p.y.toFixed(2)}, ${p.z.toFixed(2)}`;
    $('action-count').textContent = `${physics.jumpCount} jumps · ${physics.throwCount} throws`;
  }
}
function updateCrop() {
  const c = ['x', 'y', 'z'].map(k => Number($(`crop-${k}`).value));
  const s = ['w', 'h', 'd'].map(k => Number($(`crop-${k}`).value));
  if (c.every(Number.isFinite) && s.every(x => Number.isFinite(x) && x > 0)) {
    selectionBox.position.set(...c); selectionBox.scale.set(...s);
  }
  selectionBox.visible = state.panel && document.querySelector('[data-page="extract"]')?.classList.contains('hidden') === false && $('crop-preview').checked;
}
async function extractSelection() {
  const button = $('extract'); button.disabled = true;
  try {
    if (!rawPly) {
      $('crop-status').textContent = 'Loading the original Gaussian records…';
      const [plyResponse, idsResponse] = await Promise.all([fetch(manifest.scene_url), fetch('assets/scene.indices.bin')]);
      if (!plyResponse.ok || !idsResponse.ok) throw new Error('Could not load the source geometry.');
      rawPly = parsePly(new Uint8Array(await plyResponse.arrayBuffer()));
      sourceIds = new Uint32Array(await idsResponse.arrayBuffer());
      if (sourceIds.length !== rawPly.count) throw new Error('Source index map does not match the scene.');
    }
    const center = ['x', 'y', 'z'].map(k => Number($(`crop-${k}`).value));
    const size = ['w', 'h', 'd'].map(k => Number($(`crop-${k}`).value));
    const crop = cropPly(rawPly, frame, center, size);
    const id = `custom_${crypto.randomUUID().slice(0, 8)}`;
    const def = { id, displayName: $('crop-name').value.trim() || 'My prop', count: crop.count,
      source_center: crop.sourceCenter, bounds: { center: crop.sourceCenter, size: crop.sourceSize },
      role: 'prop_candidate', reviewed: false, bytes: crop.bytes,
      source_indices: crop.indices.map(i => sourceIds[i]) };
    state.crop = { ...crop, name: def.displayName, source_indices: crop.indices.map(i => sourceIds[i]) };
    manifest.props.push(def); selectDef(def); await templateFor(def);
    $('export-crop').disabled = false; $('crop-status').textContent = `${crop.count.toLocaleString()} Gaussians extracted. The prop is in the library; review it, then spawn a copy.`;
    renderLibrary(); toast('Custom prop extracted with its original Gaussian attributes.');
  } catch (error) { $('crop-status').textContent = error.message; toast(error.message); }
  finally { button.disabled = false; }
}

function wireUi() {
  document.querySelectorAll('[data-mode]').forEach(b => b.onclick = () => {
    state.mode = b.dataset.mode;
    document.querySelectorAll('[data-mode]').forEach(x => x.classList.toggle('active', x === b));
    state.phase = 'menu';
  });
  $('enter').onclick = enter; $('resume').onclick = enter; $('close-panel').onclick = enter;
  $('menu-button').onclick = pause; $('back-menu').onclick = () => { show('result', false); state.phase = 'menu'; pause(); };
  $('again').onclick = () => { startRound(); enter(); };
  $('props-button').onclick = () => openPanel('props'); $('review-from-menu').onclick = () => openPanel('props');
  $('jump-button').onclick = () => { physics.jump(); renderer.domElement.focus(); };
  $('morph-button').onclick = () => { morph(); renderer.domElement.focus(); };
  $('grab-button').onclick = () => {
    if (!state.target && !physics.held) {
      const p = physics.player.translation();
      const nearby = propViews.map(v => ({ v, d: v.view.position.distanceTo(new THREE.Vector3(p.x, p.y, p.z)) }))
        .filter(x => x.d < 3).sort((a, b) => a.d - b.d);
      state.target = nearby[0]?.v ?? null;
    }
    grab(); renderer.domElement.focus();
  };
  $('throw-button').onclick = () => { throwHeld(); renderer.domElement.focus(); };
  $('reset-button').onclick = () => { physics.reset(); state.morph = null; if (skin) skin.visible = false; $('skin-label').textContent = 'Human'; toast('Player and movable copies reset.'); };
  document.querySelectorAll('[data-tab]').forEach(b => b.onclick = () => openPanel(b.dataset.tab));
  $('show-scan').onchange = () => roomRoot.visible = $('show-scan').checked;
  $('show-colliders').onchange = () => debugRoot.visible = $('show-colliders').checked;
  $('orientation').onchange = async () => { $('orientation').disabled = true; try { await buildRoom(); toast('Room orientation changed. Check the floor and collision overlay.'); } finally { $('orientation').disabled = false; } };
  $('floor-offset').oninput = () => $('floor-value').textContent = Number($('floor-offset').value).toFixed(2);
  $('apply-floor').onclick = async () => { state.floorOffset = Number($('floor-offset').value); await buildRoom(); toast('Floor adjustment applied.'); };
  $('save-prop').onclick = () => {
    if (!state.selected) return;
    reviews[state.selected.id] = { name: $('prop-label').value.trim() || state.selected.id, reviewed: $('prop-reviewed').checked };
    try { localStorage.setItem(reviewStorageKey, JSON.stringify(reviews)); } catch {}
    renderLibrary(); toast('Review saved on this browser. Export to keep a portable copy.');
  };
  $('export-reviews').onclick = () => download('prop-reviews.json', JSON.stringify({
    source_sha256: manifest.source_sha256, units: manifest.units, frame,
    props: manifest.props.map(p => ({ id: p.id, role: p.role, ...reviews[p.id], bounds: p.bounds,
      source_center: p.source_center, count: p.count, source_indices: p.source_indices ?? null,
      source_index_file: p.indices ?? null })),
    custom_selection: state.crop ? { name: state.crop.name, source_indices: state.crop.source_indices } : null }, null, 2));
  for (const k of ['x', 'y', 'z', 'w', 'h', 'd']) $(`crop-${k}`).oninput = updateCrop;
  $('crop-preview').onchange = updateCrop; $('extract').onclick = extractSelection;
  $('pick-center').onclick = () => {
    state.pickPoint = true; show('workbench', false);
    toast('Click the object in the captured room. Drag to orbit if needed.');
  };
  $('export-crop').onclick = () => { if (state.crop) download('selected-prop.ply', state.crop.bytes, 'application/octet-stream'); };
  document.addEventListener('keydown', event => {
    if (['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON'].includes(event.target.tagName)) return;
    const key = event.key.toLowerCase(); keys.add(key);
    if (key === 'escape') { pause(); return; }
    if (!state.playing || event.repeat) return;
    if ([' ', 'w', 'a', 's', 'd'].includes(key)) event.preventDefault();
    if (key === ' ') physics.jump();
    if (key === 'e') grab();
    if (key === 'q') throwHeld();
    if (key === 'f') morph();
    if (key === 'v') state.thirdPerson = !state.thirdPerson;
    if (key === 'r') $('reset-button').click();
  });
  document.addEventListener('keyup', e => keys.delete(e.key.toLowerCase()));
  window.addEventListener('blur', () => { keys.clear(); if (state.playing) pause(); });
  const canvas = renderer.domElement;
  canvas.addEventListener('pointerdown', event => {
    state.pointerDown = true; state.dragging = false; state.lastPointer = [event.clientX, event.clientY];
  });
  canvas.addEventListener('pointerup', async event => {
    state.pointerDown = false;
    if (state.dragging) return;
    if (state.panel && (event.shiftKey || state.pickPoint)) {
      raycaster.setFromCamera(new THREE.Vector2(event.clientX / innerWidth * 2 - 1, 1 - event.clientY / innerHeight * 2), camera);
      const hits = raycaster.intersectObject(scan, false);
      if (hits[0]) {
        const p = hits[0].point;
        ['x', 'y', 'z'].forEach(k => $(`crop-${k}`).value = p[k].toFixed(3));
        state.pickPoint = false; openPanel('extract'); updateCrop(); toast('Selection center set. Adjust the box around the object.');
      } else toast('No Gaussian hit. Try a denser part of the scan.');
      return;
    }
    if (state.playing) { renderer.domElement.focus(); inspectTarget(); }
  });
  document.addEventListener('mousemove', event => {
    if (!state.playing) return;
    const locked = document.pointerLockElement === canvas;
    if (locked || state.pointerDown) {
      yaw -= event.movementX * .0025; pitch = THREE.MathUtils.clamp(pitch - event.movementY * .0025, -1.35, 1.35);
      if (Math.abs(event.movementX) + Math.abs(event.movementY) > 2) state.dragging = true;
    }
  });
  canvas.addEventListener('dblclick', () => { if (state.playing) canvas.requestPointerLock?.()?.catch?.(() => {}); });
  document.addEventListener('pointerlockchange', () => {
    if (document.pointerLockElement) state.hadPointerLock = true;
    else { keys.clear(); if (state.hadPointerLock && state.playing) pause(); state.hadPointerLock = false; }
  });
  document.querySelectorAll('[data-walk]').forEach(button => {
    const mapping = { forward: 'w', back: 's', left: 'a', right: 'd' };
    button.onpointerdown = event => { event.preventDefault(); keys.add(mapping[button.dataset.walk]); button.setPointerCapture(event.pointerId); };
    button.onpointerup = button.onpointercancel = () => keys.delete(mapping[button.dataset.walk]);
  });
  addEventListener('resize', () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });
}

function animate(milliseconds) {
  const time = milliseconds / 1000, dt = Math.min(.05, Math.max(0, time-lastTime)); lastTime = time;
  if (!physics) { renderer.render(scene, camera); return; }
  const x = Number(keys.has('d')) - Number(keys.has('a'));
  const z = Number(keys.has('s')) - Number(keys.has('w'));
  const direction = new THREE.Vector3(x, 0, z);
  if (direction.lengthSq() > 1) direction.normalize();
  direction.applyAxisAngle(new THREE.Vector3(0, 1, 0), yaw).multiplyScalar(state.morph ? 1.6 : 2.3);
  if (!state.playing) direction.set(0, 0, 0);
  camera.getWorldDirection(forward);
  const hold = camera.position.clone().addScaledVector(forward, 1.4);
  if (state.playing) {
    accumulator += dt;
    let steps = 0;
    while (accumulator >= 1/60 && steps++ < 4) { physics.step(direction, hold); accumulator -= 1/60; }
    updateRound(dt, x !== 0 || z !== 0);
  } else accumulator = 0;
  syncProps(); moveCamera(dt);
  if (Math.floor(time * 10) !== Math.floor((time-dt) * 10)) updateTarget();
  updateHud(time, dt); renderer.render(scene, camera);
}

async function boot() {
  try {
    const response = await fetch('assets/scene.json');
    if (!response.ok) throw new Error('Scene assets missing. Run the segmentation/export command first.');
    manifest = await response.json();
    reviewStorageKey = `prophunt-reviews-v1-${manifest.source_sha256}`;
    reviews = readLocal(reviewStorageKey, {});
    $('capture-stats').textContent = `${manifest.rendered_gaussians.toLocaleString()} Gaussians · ${manifest.props.length} candidate regions`;
    $('source-count').textContent = manifest.source_gaussians.toLocaleString();
    $('render-count').textContent = manifest.rendered_gaussians.toLocaleString();
    $('load-detail').textContent = 'Loading your captured room…';
    scan = new SplatMesh({ url: manifest.scene_url, onProgress: e => {
      if (e.total) $('load-detail').textContent = `Loading room · ${Math.round(e.loaded / e.total * 100)}%`;
    } }); roomRoot.add(scan);
    await Promise.all([scan.initialized, initPhysics()]);
    $('load-detail').textContent = 'Preparing movable copies and collision shapes…';
    await buildRoom(); wireUi(); renderLibrary(); selectDef(manifest.props[0]);
    state.loading = false; show('loading', false); show('welcome');
    $('physics-state').textContent = 'Ready · Rapier';
  } catch (error) {
    console.error(error); $('load-detail').textContent = `Couldn't start: ${error.message}`;
    document.querySelector('.loading h2').textContent = 'The room needs attention';
    document.querySelector('.spinner').style.display = 'none';
  }
}
renderer.setAnimationLoop(animate);
boot();
