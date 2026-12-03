import test, { before } from 'node:test';
import assert from 'node:assert/strict';
import { initPhysics, RoomPhysics } from '../src/physics.js';
before(async () => { await initPhysics(); });
const room = { width: 4, depth: 7, height: 3 };
function settle(p, steps = 60) { for (let i = 0; i < steps; i++) p.step(); }

test('player stays on the floor and cannot walk through the room boundary', () => {
  const p = new RoomPhysics(room);
  try {
    settle(p);
    assert.ok(p.grounded);
    assert.ok(p.player.translation().y > .82 && p.player.translation().y < .92);
    for (let i = 0; i < 360; i++) p.step({ x: 0, z: -2.3 });
    assert.ok(p.player.translation().z >= -3.3, 'capsule must stay inside the far wall');
    assert.ok(p.player.translation().z < -3);
  } finally { p.dispose(); }
});

test('jump rises, lands, and rejects a second airborne jump', () => {
  const p = new RoomPhysics(room);
  try {
    settle(p); const start = p.player.translation().y;
    assert.equal(p.jump(), true); p.step(); assert.equal(p.jump(), false);
    let highest = start;
    for (let i = 0; i < 150; i++) { p.step(); highest = Math.max(highest, p.player.translation().y); }
    assert.ok(highest > start + .65);
    assert.ok(Math.abs(p.player.translation().y - start) < .05);
    assert.equal(p.jumpCount, 1);
  } finally { p.dispose(); }
});

test('morph changes the collider height while keeping feet on the same floor', () => {
  const p = new RoomPhysics(room);
  try {
    settle(p); const foot = p.player.translation().y - p.height / 2;
    p.resizePlayer(.5, .18); settle(p, 20);
    assert.ok(Math.abs(p.player.translation().y - p.height / 2 - foot) < .05);
    p.resizePlayer(1.7); settle(p, 20);
    assert.ok(Math.abs(p.player.translation().y - .85 - foot) < .05);
  } finally { p.dispose(); }
});

test('a prop settles, follows a grab target, then travels under throw velocity and resets', () => {
  const p = new RoomPhysics(room);
  try {
    const prop = p.addProp('test', [0, 1.2, 0], [.5, .4, .5]);
    settle(p, 120);
    assert.ok(Math.abs(prop.body.translation().y - .2) < .06);
    p.grab(prop);
    for (let i = 0; i < 90; i++) p.step({ x: 0, z: 0 }, { x: 0, y: 1.2, z: .8 });
    assert.ok(Math.abs(prop.body.translation().y - 1.2) < .1);
    const before = prop.body.translation().z;
    p.release({ x: 0, y: 3, z: -5 }); settle(p, 15);
    assert.ok(prop.body.translation().z < before - .7);
    assert.equal(p.throwCount, 1); assert.equal(p.held, null);
    p.reset(); assert.ok(Math.abs(prop.body.translation().y - 1.2) < .001);
  } finally { p.dispose(); }
});
