import test from 'node:test';
import assert from 'node:assert/strict';
import { parsePly, subsetPly, cropPly, sourceToGame, gameToSource } from '../src/ply.js';
function fixture(n = 16) {
  const header = new TextEncoder().encode(`ply\nformat binary_little_endian 1.0\nelement vertex ${n}\nproperty float x\nproperty float y\nproperty float z\nproperty float opacity\nproperty float f_rest_0\nend_header\n`);
  const bytes = new Uint8Array(header.length + n * 20); bytes.set(header);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < n; i++) {
    [i / 20, .1, -.2, i / 7, -i * .123].forEach((v, j) => view.setFloat32(header.length + i * 20 + j * 4, v, true));
  }
  return bytes;
}
test('subsets preserve whole Gaussian records, including opaque extra attributes', () => {
  const original = parsePly(fixture());
  const subset = parsePly(subsetPly(original, [7, 2, 12]));
  assert.equal(subset.count, 3);
  [7, 2, 12].forEach((source, i) => assert.deepEqual(
    subset.bytes.slice(subset.offset + i * subset.stride, subset.offset + (i + 1) * subset.stride),
    original.bytes.slice(original.offset + source * original.stride, original.offset + (source + 1) * original.stride)));
});
test('game/source frame conversion round trips with a rotation, origin and scale', () => {
  const frame = { origin: [1, 2, 3], scale: 7, basis: [[1, 0, 0], [0, 0, 1], [0, -1, 0]] };
  const original = [5, 7, -2], back = gameToSource(sourceToGame(original, frame), frame);
  back.forEach((v, i) => assert.ok(Math.abs(v - original[i]) < 1e-10));
});
test('box extraction selects the intended records without changing their properties', () => {
  const original = parsePly(fixture());
  const frame = { origin: [0, 0, 0], scale: 1, basis: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] };
  const crop = cropPly(original, frame, [.3, .1, -.2], [.65, .3, .3]);
  assert.deepEqual(crop.indices, Array.from({ length: 13 }, (_, i) => i));
  assert.equal(parsePly(crop.bytes).count, 13);
  assert.throws(() => cropPly(original, frame, [0, 0, 0], [-1, 1, 1]), /positive/);
});
test('malformed or truncated PLY data is rejected', () => {
  assert.throws(() => parsePly(fixture().slice(0, -1)), /size/);
  assert.throws(() => subsetPly(parsePly(fixture()), [-1]), /index/);
});
