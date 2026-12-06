// Native depth pixels are camera +X right, +Y up, -Z forward; metres.
export function displayTurns(metadata) {
  const a = metadata?.texture_to_view_affine;
  return a ? ((Math.round(Math.atan2(a[3], a[0]) / (Math.PI / 2)) % 4) + 4) % 4 : 0;
}
export function rotateUV(u, v, turns) {
  for (let i = 0; i < turns; i++) [u, v] = [1 - v, u];
  return [u, v];
}
export function rotatedIntrinsics(m, turns) {
  let [fx, fy, cx, cy] = m.depth_intrinsics_fx_fy_cx_cy;
  let w = m.depth_width, h = m.depth_height;
  for (let i = 0; i < turns; i++) [fx, fy, cx, cy, w, h] = [fy, fx, h - cy, cx, h, w];
  return { fx, fy, cx, cy, w, h };
}
export function localPoint(m, x, y, mm) {
  const [fx, fy, cx, cy] = m.depth_intrinsics_fx_fy_cx_cy;
  const z = mm / 1000;
  return [(x-cx)*z/fx, (cy-y)*z/fy, -z];
}
export function pixelIndices(depths, confidence, m, variant) {
  const result = [];
  for (let i = 0; i < depths.length; i++) {
    if (depths[i] < m.min_depth_mm || depths[i] > m.max_depth_mm) continue;
    if (variant === 'filtered' && confidence[i] < m.raw_confidence_threshold) continue;
    result.push(i);
  }
  return result;
}

export function floatColors(attribute) {
  const result = new Float32Array(attribute.count*3);
  for (let i=0;i<attribute.count;i++) {
    result[i*3]=attribute.getX(i); result[i*3+1]=attribute.getY(i); result[i*3+2]=attribute.getZ(i);
  }
  return result;
}
