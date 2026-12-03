const types = { float: 4, float32: 4, double: 8, float64: 8, uchar: 1, uint8: 1,
  char: 1, int8: 1, ushort: 2, uint16: 2, short: 2, int16: 2, int: 4, uint: 4, int32: 4, uint32: 4 };

export function parsePly(bytes) {
  if (!(bytes instanceof Uint8Array)) bytes = new Uint8Array(bytes);
  const prefix = new TextDecoder().decode(bytes.subarray(0, Math.min(bytes.length, 65536)));
  const end = prefix.indexOf('end_header\n');
  if (end < 0 || !prefix.startsWith('ply\n') || !prefix.includes('format binary_little_endian 1.0'))
    throw new Error('Expected a binary little-endian Gaussian PLY.');
  const header = prefix.slice(0, end + 11);
  const countMatch = header.match(/^element vertex (\d+)$/m);
  if (!countMatch) throw new Error('PLY has no vertex count.');
  const count = Number(countMatch[1]);
  let stride = 0;
  const fields = {};
  for (const line of header.split('\n')) {
    const words = line.trim().split(/\s+/);
    if (words[0] === 'element' && words[1] !== 'vertex' && Number(words[2]) !== 0)
      throw new Error('Only vertex PLYs are supported.');
    if (words[0] === 'property') {
      if (words.length !== 3 || !types[words[1]]) throw new Error('Unsupported PLY property.');
      fields[words[2]] = { offset: stride, type: words[1] };
      stride += types[words[1]];
    }
  }
  for (const key of ['x', 'y', 'z']) {
    if (!fields[key] || !['float', 'float32'].includes(fields[key].type)) throw new Error('Expected float32 XYZ positions.');
  }
  const offset = new TextEncoder().encode(header).length;
  if (offset + stride * count !== bytes.length) throw new Error('PLY size does not match its vertex count.');
  return { bytes, header, count, stride, offset, fields,
    view: new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength) };
}

export function subsetPly(ply, indices) {
  const header = new TextEncoder().encode(ply.header.replace(/^element vertex \d+$/m, `element vertex ${indices.length}`));
  const output = new Uint8Array(header.length + indices.length * ply.stride);
  output.set(header);
  indices.forEach((index, i) => {
    if (!Number.isInteger(index) || index < 0 || index >= ply.count) throw new Error('Invalid source index.');
    const start = ply.offset + index * ply.stride;
    output.set(ply.bytes.subarray(start, start + ply.stride), header.length + i * ply.stride);
  });
  return output;
}

export function sourceToGame(point, frame) {
  const p = point.map((x, i) => x - frame.origin[i]);
  return frame.basis.map(row => row.reduce((s, x, i) => s + x * p[i], 0) * frame.scale);
}
export function gameToSource(point, frame) {
  return frame.origin.map((o, i) => o + frame.basis.reduce((s, row, j) => s + row[i] * point[j] / frame.scale, 0));
}
export function sizeToGame(size, frame) {
  return frame.basis.map(row => row.reduce((s, x, i) => s + Math.abs(x) * size[i], 0) * frame.scale);
}

export function cropPly(ply, frame, center, size) {
  if (!size.every(x => Number.isFinite(x) && x > 0) || !center.every(Number.isFinite))
    throw new Error('Selection bounds must be finite with positive sizes.');
  const ids = [], lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < ply.count; i++) {
    const at = ply.offset + i * ply.stride;
    const source = ['x', 'y', 'z'].map(k => ply.view.getFloat32(at + ply.fields[k].offset, true));
    const game = sourceToGame(source, frame);
    if (game.every((x, j) => Number.isFinite(x) && Math.abs(x - center[j]) <= size[j] / 2)) {
      ids.push(i);
      source.forEach((x, j) => { lo[j] = Math.min(lo[j], x); hi[j] = Math.max(hi[j], x); });
    }
  }
  if (ids.length < 10) throw new Error('Fewer than 10 Gaussians selected. Enlarge or reposition the box.');
  if (ids.length > 80000) throw new Error('This box contains over 80,000 Gaussians. Select a smaller object.');
  return { bytes: subsetPly(ply, ids), indices: ids, count: ids.length,
    sourceCenter: lo.map((x, j) => (x + hi[j]) / 2), sourceSize: lo.map((x, j) => hi[j] - x) };
}
