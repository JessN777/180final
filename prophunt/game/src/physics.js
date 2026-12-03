import RAPIER from '@dimforge/rapier3d-compat';

let initialization;
export async function initPhysics() {
  initialization ??= RAPIER.init();
  await initialization;
}

const groups = (member, filter) => (member << 16) | filter;
const PLAYER = groups(1, 6), STATIC = groups(2, 7), PROP = groups(4, 7);

export class RoomPhysics {
  constructor(room) {
    this.room = room;
    this.world = new RAPIER.World({ x: 0, y: -9.81, z: 0 });
    this.world.timestep = 1 / 60;
    this.props = [];
    this.held = null;
    this.height = 1.7;
    this.radius = .22;
    this.verticalSpeed = 0;
    this.grounded = false;
    this.jumpCount = 0;
    this.throwCount = 0;
    this.solids = [];
    const w = room.width / 2, d = room.depth / 2, h = Math.max(3, room.height);
    this.addStatic([0, -.15, 0], [w + .2, .15, d + .2]);
    this.addStatic([-w - .1, h / 2, 0], [.1, h / 2, d + .2]);
    this.addStatic([w + .1, h / 2, 0], [.1, h / 2, d + .2]);
    this.addStatic([0, h / 2, -d - .1], [w + .2, h / 2, .1]);
    this.addStatic([0, h / 2, d + .1], [w + .2, h / 2, .1]);
    this.spawn = { x: 0, y: this.height / 2 + .08, z: Math.max(.3, d - .8) };
    this.player = this.world.createRigidBody(RAPIER.RigidBodyDesc.kinematicPositionBased()
      .setTranslation(this.spawn.x, this.spawn.y, this.spawn.z));
    this.playerCollider = this.world.createCollider(RAPIER.ColliderDesc.capsule(
      this.height / 2 - this.radius, this.radius).setCollisionGroups(PLAYER), this.player);
    this.controller = this.world.createCharacterController(.015);
    this.controller.enableAutostep(.25, .15, true);
    this.controller.enableSnapToGround(.2);
    this.controller.setApplyImpulsesToDynamicBodies(true);
    this.world.step();
  }
  addStatic(position, half) {
    const collider = this.world.createCollider(RAPIER.ColliderDesc.cuboid(...half)
      .setTranslation(...position).setFriction(.8).setCollisionGroups(STATIC));
    this.solids.push({ collider, position, half });
  }
  addProp(id, position, size) {
    const half = size.map(x => Math.max(.035, x / 2));
    const body = this.world.createRigidBody(RAPIER.RigidBodyDesc.dynamic().setTranslation(...position)
      .setLinearDamping(.5).setAngularDamping(.8).setCcdEnabled(true));
    const collider = this.world.createCollider(RAPIER.ColliderDesc.cuboid(...half)
      .setMass(1).setRestitution(.18).setFriction(.75).setCollisionGroups(PROP), body);
    const prop = { id, body, collider, size, initial: [...position] };
    this.props.push(prop);
    return prop;
  }
  jump() {
    if (!this.grounded) return false;
    this.verticalSpeed = 4.4;
    this.grounded = false;
    this.jumpCount++;
    return true;
  }
  resizePlayer(height, radius = .22) {
    const oldHalf = this.height / 2;
    this.height = Math.max(.4, height);
    this.radius = Math.min(radius, this.height / 2 - .02);
    const p = this.player.translation();
    this.playerCollider.setShape(new RAPIER.Capsule(this.height / 2 - this.radius, this.radius));
    this.player.setTranslation({ x: p.x, y: Math.max(this.height / 2 + .025, p.y - oldHalf + this.height / 2), z: p.z }, true);
    this.verticalSpeed = 0;
  }
  grab(prop) {
    if (this.held === prop) { this.release(); return false; }
    this.release();
    this.held = prop;
    prop.body.setGravityScale(0, true);
    prop.body.setLinearDamping(7);
    prop.collider.setCollisionGroups(groups(4, 6));
    return true;
  }
  release(velocity = null) {
    const prop = this.held;
    if (!prop) return;
    prop.body.setGravityScale(1, true);
    prop.body.setLinearDamping(.5);
    prop.collider.setCollisionGroups(PROP);
    if (velocity) {
      prop.body.setLinvel(velocity, true);
      prop.body.setAngvel({ x: .8, y: 1.2, z: .4 }, true);
      this.throwCount++;
    }
    this.held = null;
  }
  step(movement = { x: 0, z: 0 }, holdTarget = null) {
    const dt = 1 / 60;
    this.verticalSpeed = Math.max(-15, this.verticalSpeed - 9.81 * dt);
    if (this.held && holdTarget) {
      const p = this.held.body.translation();
      const goal = { x: Math.max(-this.room.width / 2 + .2, Math.min(this.room.width / 2 - .2, holdTarget.x)),
        y: Math.max(.25, holdTarget.y),
        z: Math.max(-this.room.depth / 2 + .2, Math.min(this.room.depth / 2 - .2, holdTarget.z)) };
      const v = { x: (goal.x - p.x) * 10, y: (goal.y - p.y) * 10, z: (goal.z - p.z) * 10 };
      const length = Math.hypot(v.x, v.y, v.z);
      if (length > 10) for (const k of ['x', 'y', 'z']) v[k] *= 10 / length;
      this.held.body.setLinvel(v, true);
      this.held.body.setAngvel({ x: 0, y: 0, z: 0 }, true);
    }
    this.controller.computeColliderMovement(this.playerCollider,
      { x: movement.x * dt, y: this.verticalSpeed * dt, z: movement.z * dt },
      RAPIER.QueryFilterFlags.EXCLUDE_SENSORS, undefined, collider => collider !== this.held?.collider);
    const delta = this.controller.computedMovement(), p = this.player.translation();
    this.player.setNextKinematicTranslation({ x: p.x + delta.x, y: p.y + delta.y, z: p.z + delta.z });
    this.grounded = this.controller.computedGrounded();
    if (this.grounded && this.verticalSpeed < 0) this.verticalSpeed = 0;
    this.world.step();
    if (this.player.translation().y < -3) this.reset();
  }
  reset() {
    this.release();
    this.resizePlayer(1.7);
    this.player.setTranslation(this.spawn, true);
    this.player.setNextKinematicTranslation(this.spawn);
    this.verticalSpeed = 0;
    for (const prop of this.props) {
      prop.body.setTranslation({ x: prop.initial[0], y: prop.initial[1], z: prop.initial[2] }, true);
      prop.body.setRotation({ x: 0, y: 0, z: 0, w: 1 }, true);
      prop.body.setLinvel({ x: 0, y: 0, z: 0 }, true);
      prop.body.setAngvel({ x: 0, y: 0, z: 0 }, true);
    }
  }
  visible(from, to, exclude = null) {
    const d = { x: to.x - from.x, y: to.y - from.y, z: to.z - from.z };
    const distance = Math.hypot(d.x, d.y, d.z);
    if (distance < .01) return true;
    for (const k of ['x', 'y', 'z']) d[k] /= distance;
    const hit = this.world.castRay(new RAPIER.Ray(from, d), distance, true, undefined,
      undefined, this.playerCollider, exclude?.body);
    return hit === null || hit.timeOfImpact >= distance - .15;
  }
  dispose() { this.world.free(); }
}
