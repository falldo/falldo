import * as THREE from 'three';
import { OrbitControls } from './vendor/three/OrbitControls.js';
import { PLYLoader } from './vendor/three/PLYLoader.js';
import { displayTurns, rotateUV, rotatedIntrinsics, localPoint, pixelIndices, floatColors } from './capture-math.js';

const $ = (id) => document.getElementById(id);
const loader = new PLYLoader();
let renderer, scene, camera, controls, cloud, grid, axes;
let entries = [];
let loadVersion = 0;
let center = new THREE.Vector3();
let span = 1;
let capture = null, photograph = null, depths = null, confidence = null;
let rgbBytes = null, originalColors = null, pointPixels = [], marker = null;
let captureMode = false, selectedPixel = null;
let surface = null, surfaceOriginal = null, surfaceSmoothed = null, surfaceDepth = null;
let surfaceSupported = new Set();
let inferredShape = null, shapePhotograph = null, previousColourMode = 'rgb';

function clearInferred() {
  if (inferredShape) { scene.remove(inferredShape); inferredShape.geometry.dispose(); inferredShape.material.dispose(); }
  inferredShape = shapePhotograph = null;
  $('shape-overlay').disabled = true; $('shape-overlay').checked = false;
  $('shape-legend').hidden = true;
  $('model-mode').querySelector('[value="inferred"]').disabled = true;
  $('colour-mode').querySelector('[value="proxy"]').disabled = true;
}

function clearSurface() {
  if (surface) { scene.remove(surface); surface.material.dispose(); }
  surfaceOriginal?.dispose(); surfaceSmoothed?.dispose();
  surface = surfaceOriginal = surfaceSmoothed = surfaceDepth = null;
  surfaceSupported = new Set();
  $('model-mode').disabled = true; $('model-mode').value = 'points';
  for (const value of ['original','smoothed']) $('model-mode').querySelector(`[value="${value}"]`).disabled = true;
  $('wireframe').disabled = true; $('wireframe').checked = false;
  $('surface-download').hidden = true; $('surface-download').removeAttribute('href');
  $('surface-info').textContent = '이 캡처에는 생성된 표면이 없어요. 원본 점군을 표시합니다.';
  $('point-size').disabled = false;
}

function modelMode() {
  if (!cloud) return;
  const mode = $('model-mode').value;
  if (mode === 'inferred' && !inferredShape) return;
  if ((mode === 'original' || mode === 'smoothed') && !surface) return;
  cloud.visible = mode === 'points';
  if (surface) {
    surface.visible = mode === 'original' || mode === 'smoothed';
    surface.geometry = mode === 'original' ? surfaceOriginal : surfaceSmoothed;
  }
  if (inferredShape) inferredShape.visible = mode === 'inferred';
  $('wireframe').disabled = mode === 'points'; $('point-size').disabled = mode !== 'points';
  for (const object of [surface,inferredShape].filter(Boolean)) object.material.wireframe = $('wireframe').checked;
  const base = capture.url.slice(0,capture.url.lastIndexOf('/')+1);
  if (mode === 'inferred') {
    if ($('colour-mode').value !== 'proxy') previousColourMode = $('colour-mode').value;
    $('colour-mode').querySelector('[value="proxy"]').disabled = false;
    $('colour-mode').value = 'proxy'; $('colour-mode').disabled = true;
    $('color-note').textContent = '주황색 상자와 회색 지지면은 추정 형상입니다. 사진 색이나 원시 측정 표면이 아닙니다.';
    const d = capture.object_shape.dimensions_m;
    $('surface-info').textContent = `SAM 분할 + 직육면체 가정 · 치수 추정 ${(d.width*100).toFixed(1)} × ${(d.length*100).toFixed(1)} × ${(d.height*100).toFixed(1)} cm · 실측 미검증. 주변의 작은 지지면만 표시합니다.`;
    $('surface-download').href = base+'object_shape.obj'; $('surface-download').textContent = '추정 형상 OBJ 저장'; $('surface-download').hidden = false;
  } else {
    if ($('colour-mode').value === 'proxy') $('colour-mode').value = previousColourMode;
    $('colour-mode').querySelector('[value="proxy"]').disabled = true;
    $('colour-mode').disabled = false; colourMode();
    $('surface-download').hidden = !surface;
    if (surface) { $('surface-download').href = base+'surface_smoothed.obj'; $('surface-download').textContent = '요철 완화 OBJ 저장'; }
    const report = capture.surface;
    const labels = {points:'원본 점군',original:'원본 깊이를 연결한 표면',smoothed:'작은 깊이 흔들림을 줄인 표면'};
    $('surface-info').textContent = report ? `${labels[mode]} · ${report.triangle_count.toLocaleString('ko-KR')}개 삼각형 · 한 시점에서 보인 면만 포함하며 뒷면은 열려 있어요.` : '원본 점군입니다. 추정 형상과 구분해서 확인하세요.';
  }
  document.documentElement.dataset.modelMode = mode;
  if (selectedPixel) selectPixel(...selectedPixel);
}

function focusSelected() {
  if (!marker?.visible || !cloud) return;
  captureMode = false;
  const direction = camera.position.clone().sub(controls.target).normalize();
  if (direction.lengthSq()<.1) direction.set(1,.75,1).normalize();
  const target = marker.position.clone();
  camera.position.copy(target).addScaledVector(direction,.35);
  camera.fov = 45; camera.near = .001; camera.far = 100; camera.updateProjectionMatrix();
  controls.target.copy(target); controls.minDistance = .01; controls.maxDistance = 100; controls.update();
  $('view-title').textContent = '선택한 위치 확대 · 원본/보정 표면 비교';
}

function resetControls() {
  // OrbitControls caches its orbit axis from camera.up when constructed.
  controls?.dispose();
  controls = new OrbitControls(camera,renderer.domElement);
  controls.enableDamping = false;
  controls.addEventListener('start',()=> { captureMode = false; $('view-title').textContent = '자유 회전 · 촬영 시점 버튼으로 복귀'; });
}

function resetReference() {
  clearSurface();
  clearInferred();
  capture = photograph = depths = confidence = rgbBytes = originalColors = null;
  pointPixels = []; selectedPixel = null; captureMode = false;
  if (marker) { scene.remove(marker); marker.geometry.dispose(); marker.material.dispose(); marker = null; }
  $('reference').hidden = true; $('reference-empty').hidden = false;
  $('original-photo').hidden = true; $('original-photo').removeAttribute('href');
  $('capture-view').disabled = true; $('colour-mode').disabled = true; $('colour-mode').value = 'depth';
  $('focus-selected').disabled = true;
  $('colour-mode').querySelector('[value="rgb"]').disabled = true;
  $('selection').textContent = '사진을 누르면 대응하는 점의 깊이를 확인할 수 있어요.';
  $('color-note').textContent = '색상은 깊이 구분용입니다. 실제 물체 색이 아닙니다.';
}

function drawReference() {
  if (!photograph) return;
  const canvas = $('reference'), ctx = canvas.getContext('2d');
  const turns = displayTurns(capture.metadata);
  const w = photograph.naturalWidth, h = photograph.naturalHeight;
  canvas.width = turns % 2 ? h : w; canvas.height = turns % 2 ? w : h;
  ctx.save(); ctx.translate(canvas.width/2,canvas.height/2); ctx.rotate(turns*Math.PI/2);
  ctx.drawImage(shapePhotograph && $('shape-overlay').checked ? shapePhotograph : photograph,-w/2,-h/2); ctx.restore();
  if (selectedPixel) {
    const m = capture.metadata;
    const [u,v] = rotateUV(selectedPixel[0]/m.depth_width, selectedPixel[1]/m.depth_height, turns);
    const x = u*canvas.width, y = v*canvas.height;
    ctx.strokeStyle = '#ff43c6'; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(x,y,9,0,Math.PI*2); ctx.moveTo(x-15,y);ctx.lineTo(x+15,y);ctx.moveTo(x,y-15);ctx.lineTo(x,y+15);ctx.stroke();
  }
}

function selectPixel(x, y) {
  if (!capture || !depths) return;
  const m = capture.metadata;
  x = Math.max(0,Math.min(m.depth_width-1,Math.floor(x)));
  y = Math.max(0,Math.min(m.depth_height-1,Math.floor(y)));
  selectedPixel = [x,y]; drawReference();
  const i = y*m.depth_width+x;
  const corrected = surface && $('model-mode').value === 'smoothed';
  let mm = corrected ? surfaceDepth[i]*1000 : depths[i];
  if (marker) marker.visible = false;
  $('focus-selected').disabled = true;
  const excluded = capture.variant === 'filtered' && confidence[i] < m.raw_confidence_threshold;
  if (mm < m.min_depth_mm || mm > m.max_depth_mm || excluded) {
    $('selection').textContent = `깊이 위치 (${x}, ${y}) · ${excluded ? '신뢰도 기준에서 제외된 점' : '유효한 깊이 없음'} · 빈 공간이라는 뜻이 아닙니다.`;
    return;
  }
  if (surface?.visible && !surfaceSupported.has(i)) {
    $('selection').textContent = `깊이 위치 (${x}, ${y}) · 이 점은 표면으로 연결되지 않았어요. 원본 점군에서 확인할 수 있습니다.`;
    return;
  }
  let position = new THREE.Vector3(...localPoint(m,x,y,mm))
    .applyQuaternion(new THREE.Quaternion(...m.camera_rotation_xyzw))
    .add(new THREE.Vector3(...m.camera_translation_m));
  const inferred = inferredShape?.visible;
  if (inferred) {
    const q = new THREE.Quaternion(...m.camera_rotation_xyzw), origin = new THREE.Vector3(...m.camera_translation_m);
    const direction = new THREE.Vector3(...localPoint(m,x,y,1000)).applyQuaternion(q).normalize();
    inferredShape.updateMatrixWorld(true);
    const intersections = new THREE.Raycaster(origin,direction,.001,100).intersectObject(inferredShape);
    if (!intersections.length) { $('selection').textContent = '이 위치에는 추정 형상이 없어요. 원본 점군에서 관측값을 확인하세요.'; return; }
    position = intersections[0].point;
    mm = -position.clone().sub(origin).applyQuaternion(q.clone().invert()).z*1000;
  }
  if (!marker) {
    // Keep the selected point visible even when viewing the entire scene from far away.
    marker = new THREE.Points(new THREE.BufferGeometry().setAttribute('position',
      new THREE.Float32BufferAttribute([0,0,0],3)),
      new THREE.PointsMaterial({color:0xff43c6,size:10,sizeAttenuation:false,depthTest:false}));
    marker.renderOrder = 2; scene.add(marker);
  }
  marker.position.copy(position); marker.visible = true;
  $('focus-selected').disabled = false;
  $('selection').textContent = `깊이 위치 (${x}, ${y}) · ${inferred ? '추정 형상 앞쪽 깊이' : corrected ? '보정 후 앞쪽 깊이' : '카메라 앞쪽 깊이'} ${(mm/1000).toFixed(3)} m${!inferred && confidence ? ` · Raw 신뢰도 ${confidence[i]}/255` : ''} · 분홍색 점이 대응 위치입니다.${inferred ? ' 실측값이 아닙니다.' : ''}`;
}

function colourMode() {
  if (!cloud || !originalColors) return;
  const geometries = [cloud.geometry,surfaceOriginal,surfaceSmoothed].filter(Boolean);
  const shape = $('colour-mode').value === 'shape';
  for (const material of [cloud.material,surface?.material].filter(Boolean)) {
    material.vertexColors = !shape; material.color.set(shape ? 0xc4cdd6 : 0xffffff); material.needsUpdate = true;
  }
  if (shape) {
    $('color-note').textContent = '형태 확인용 단색입니다. 표면 모드에서 조명에 따른 굴곡을 확인하세요.';
    return;
  }
  if ($('colour-mode').value === 'rgb' && rgbBytes) {
    const colors = new Float32Array(pointPixels.length*3), color = new THREE.Color();
    pointPixels.forEach((pixel,index) => {
      color.setRGB(rgbBytes[pixel*3]/255,rgbBytes[pixel*3+1]/255,rgbBytes[pixel*3+2]/255,THREE.SRGBColorSpace);
      color.toArray(colors,index*3);
    });
    geometries.forEach(geometry=>{geometry.getAttribute('color').copyArray(colors).needsUpdate = true;});
    $('color-note').textContent = '점 색상은 촬영 사진에서 가져왔습니다. 깊이 형상의 정확도를 보장하지는 않습니다.';
  } else {
    geometries.forEach(geometry=>{geometry.getAttribute('color').copyArray(originalColors.array).needsUpdate = true;});
    $('color-note').textContent = '색상은 깊이 구분용입니다. 실제 물체 색이 아닙니다.';
  }
}

function captureProjection() {
  if (!capture || !cloud) return;
  const k = rotatedIntrinsics(capture.metadata,displayTurns(capture.metadata));
  const near = .01, far = 100;
  let left = -k.cx/k.fx*near, right = (k.w-k.cx)/k.fx*near;
  let top = k.cy/k.fy*near, bottom = -(k.h-k.cy)/k.fy*near;
  const aspect = $('viewport').clientWidth / $('viewport').clientHeight;
  if ((right-left)/(top-bottom) < aspect) {
    const extra = ((top-bottom)*aspect-(right-left))/2; left -= extra; right += extra;
  } else {
    const extra = ((right-left)/aspect-(top-bottom))/2; top += extra; bottom -= extra;
  }
  camera.near = near; camera.far = far;
  camera.projectionMatrix.makePerspective(left,right,top,bottom,near,far);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

function captureView() {
  if (!capture || !cloud) return;
  const m = capture.metadata;
  const q = new THREE.Quaternion(...m.camera_rotation_xyzw).multiply(
    new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0,0,1),displayTurns(m)*Math.PI/2));
  camera.position.set(...m.camera_translation_m); camera.quaternion.copy(q);
  camera.up.set(0,1,0).applyQuaternion(q);
  resetControls();
  controls.target.copy(camera.position).add(new THREE.Vector3(0,0,-1).applyQuaternion(q));
  controls.minDistance = .01; controls.maxDistance = 100; controls.update();
  captureMode = true; captureProjection(); grid.visible = axes.visible = false;
  $('view-title').textContent = photograph ? '촬영 시점 · 사진과 같은 방향' : '촬영 시점 · 센서 원본 방향';
  status(photograph ? '사진에서 위치를 선택하면 대응하는 점을 분홍색으로 표시해요. 드래그하면 자유롭게 회전할 수 있어요.'
    : '카메라 위치와 방향으로 돌아왔어요. 이 캡처에는 원본 사진과 휴대폰 회전 정보가 없습니다.');
}

function status(text, error = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', error);
  document.documentElement.dataset.viewerStatus = error ? 'error' : cloud ? 'ready' : 'empty';
}

function fit(top = false) {
  if (!cloud) return;
  const geometry = inferredShape?.visible ? inferredShape.geometry : cloud.geometry;
  geometry.computeBoundingBox();
  const bounds = geometry.boundingBox;
  center = bounds.getCenter(new THREE.Vector3());
  span = Math.max(bounds.getSize(new THREE.Vector3()).length(),.1);
  grid.position.set(center.x,bounds.min.y-.005,center.z); axes.position.copy(bounds.min);
  captureMode = false; grid.visible = axes.visible = true;
  camera.fov = 45;
  $('view-title').textContent = top ? '위에서 본 표면' : '전체 표면 · 자유 회전';
  const direction = top ? new THREE.Vector3(0, 1, 0.001) : new THREE.Vector3(1, 0.75, 1);
  const halfFov = THREE.MathUtils.degToRad(camera.fov / 2);
  const distance = (span / 2) / Math.sin(halfFov) * Math.max(1, 1 / camera.aspect) * 1.2;
  camera.position.copy(center).addScaledVector(direction.normalize(), distance);
  camera.up.set(0, 1, 0);
  resetControls();
  camera.near = Math.max(0.001, span / 10000);
  camera.far = Math.max(100, distance * 20);
  camera.updateProjectionMatrix();
  controls.target.copy(center);
  controls.minDistance = span * 0.02;
  controls.maxDistance = Math.max(span * 30, 10);
  controls.update();
}

function clearCloud() {
  if (!cloud) return;
  scene.remove(cloud, grid, axes);
  cloud.geometry.dispose();
  cloud.material.dispose();
  grid.geometry.dispose();
  grid.material.dispose();
  axes.geometry.dispose();
  axes.material.dispose();
  cloud = null;
}

function display(buffer, name, source) {
  resetReference();
  const geometry = loader.parse(buffer);
  const positions = geometry.getAttribute('position');
  if (!positions || positions.count > 2_000_000) {
    geometry.dispose();
    throw new Error('점이 없거나 너무 많은 파일이에요. 200만 점 이하의 PLY를 선택하세요.');
  }
  if (positions.count === 0) {
    geometry.dispose();
    clearCloud();
    $('empty').hidden = false;
    $('empty').querySelector('h2').textContent = '표시할 유효한 점이 없어요';
    $('empty').querySelector('p').textContent = '다른 비교 결과를 선택하거나, 충분히 관측한 뒤 다시 촬영해 주세요.';
    $('filename').textContent = name;
    $('source').textContent = source;
    $('count').textContent = '0 점';
    ['width', 'height', 'depth'].forEach(id => $(id).textContent = '—');
    document.documentElement.dataset.pointCount = 0;
    document.documentElement.dataset.source = source;
    status('유효 점이 없어 이전 점군을 지웠어요. 빈 영역은 비어 있는 실제 공간이라는 뜻이 아닙니다.');
    return;
  }
  for (const value of positions.array) {
    if (!Number.isFinite(value)) {
      geometry.dispose();
      throw new Error('좌표에 올바르지 않은 값이 있어요. 다시 캡처해 주세요.');
    }
  }
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  const size = geometry.boundingBox.getSize(new THREE.Vector3());
  if (!Number.isFinite(size.length()) || size.length() > 10000) {
    geometry.dispose();
    throw new Error('좌표 범위가 너무 커요. 파일의 단위와 깊이 값을 확인하세요.');
  }
  clearCloud();
  const importedColor = geometry.getAttribute('color');
  // PLY colours can be normalized Uint8 attributes. Convert once before editing floats.
  if (importedColor) geometry.setAttribute('color',new THREE.BufferAttribute(floatColors(importedColor),3));
  cloud = new THREE.Points(geometry, new THREE.PointsMaterial({
    size: Number($('point-size').value), sizeAttenuation: false,
    vertexColors: Boolean(geometry.getAttribute('color')), color: 0xffffff,
  }));
  scene.add(cloud);
  center = geometry.boundingBox.getCenter(new THREE.Vector3());
  span = Math.max(size.length(), 0.1);
  const gridSize = Math.max(1, Math.ceil(Math.max(size.x, size.z) * 1.4));
  grid = new THREE.GridHelper(gridSize, Math.min(200, gridSize * 10), 0x526e7b, 0x293d4b);
  grid.position.set(center.x, geometry.boundingBox.min.y - 0.005, center.z);
  scene.add(grid);
  axes = new THREE.AxesHelper(Math.min(0.5, span * 0.2));
  axes.position.copy(geometry.boundingBox.min);
  scene.add(axes);
  $('empty').hidden = true;
  $('filename').textContent = name;
  $('source').textContent = source;
  $('count').textContent = `${positions.count.toLocaleString('ko-KR')} 점`;
  $('width').textContent = `${size.x.toFixed(3)} m`;
  $('height').textContent = `${size.y.toFixed(3)} m`;
  $('depth').textContent = `${size.z.toFixed(3)} m`;
  $('view-title').textContent = source === '합성 예제' ? '합성 책상·상자 / 실제 촬영 아님' : '한 시점에서 본 표면';
  document.documentElement.dataset.pointCount = positions.count;
  document.documentElement.dataset.source = source;
  fit();
  status(source === '합성 예제'
    ? '뷰어 확인용 합성 데이터입니다. 실제 스캔의 성공 결과가 아닙니다.'
    : '불러왔어요. 회전해서 표면의 높이 차이와 구멍을 확인하세요.');
}

async function openEntry(entry) {
  const version = ++loadVersion;
  resetReference();
  status('점군을 불러오는 중…');
  try {
    const response = await fetch(entry.url);
    if (!response.ok) throw new Error('파일을 읽지 못했어요. PC 가져오기를 다시 실행하세요.');
    const buffer = await response.arrayBuffer();
    const base = entry.url.slice(0,entry.url.lastIndexOf('/')+1);
    const read = async name => {
      const result = await fetch(base+name);
      if (!result.ok) throw new Error('대응 데이터를 읽지 못했어요. PC 가져오기를 다시 실행하세요.');
      return result.arrayBuffer();
    };
    const m = entry.metadata;
    const depthFile = entry.variant === 'full' ? 'depth_mm.bin' : 'raw_depth_mm.bin';
    const data = await Promise.all([read(depthFile),m.schema_version>=2 ? read('confidence.bin') : null,
      m.schema_version>=3 ? read('depth_rgb.bin') : null,
      entry.surface ? read('surface_original.ply') : null, entry.surface ? read('surface_smoothed.ply') : null,
      entry.surface ? read('surface_depth_m.bin') : null]);
    let image = null;
    let shapeImage = null;
    if (m.schema_version>=3) {
      image = new Image(); image.src = base+'reference_rgb.png'; await image.decode();
    }
    if (entry.object_shape) {
      shapeImage = new Image(); shapeImage.src = base+'object_shape_overlay.png'; await shapeImage.decode();
    }
    if (version !== loadVersion) return;
    display(buffer, entry.capture_id || entry.id, entry.label || '휴대폰 캡처');
    capture = entry;
    // Decode explicitly little-endian, independent of host architecture.
    const view = new DataView(data[0]);
    depths = Uint16Array.from({length:view.byteLength/2},(_,i)=>view.getUint16(i*2,true));
    confidence = data[1] ? new Uint8Array(data[1]) : null;
    rgbBytes = data[2] ? new Uint8Array(data[2]) : null;
    const pixels = m.depth_width*m.depth_height;
    if (depths.length !== pixels || confidence && confidence.length!==pixels || rgbBytes && rgbBytes.length!==pixels*3) throw new Error('대응 파일의 크기가 맞지 않아요.');
    pointPixels = pixelIndices(depths,confidence,m,entry.variant);
    if (cloud && pointPixels.length !== cloud.geometry.getAttribute('position').count) throw new Error('사진과 점군의 점 순서가 맞지 않아요.');
    $('capture-view').disabled = !cloud;
    $('colour-mode').disabled = !cloud;
    if (cloud) originalColors = cloud.geometry.getAttribute('color').clone();
    if (cloud && entry.surface) {
      surfaceOriginal = loader.parse(data[3]); surfaceSmoothed = loader.parse(data[4]);
      for (const geometry of [surfaceOriginal,surfaceSmoothed]) {
        if (geometry.getAttribute('position').count !== pointPixels.length || !geometry.index
            || geometry.index.count !== entry.surface.triangle_count*3) throw new Error('표면과 원본 점군의 대응이 맞지 않아요.');
        for (const v of geometry.getAttribute('position').array) if (!Number.isFinite(v)) throw new Error('표면 좌표가 올바르지 않아요.');
        geometry.setAttribute('color',new THREE.BufferAttribute(floatColors(geometry.getAttribute('color')),3));
        geometry.computeVertexNormals();
      }
      const correctedView = new DataView(data[5]);
      if (correctedView.byteLength !== pixels*4) throw new Error('보정 깊이 파일의 크기가 맞지 않아요.');
      surfaceDepth = Float32Array.from({length:pixels},(_,i)=>correctedView.getFloat32(i*4,true));
      for (const vertex of surfaceOriginal.index.array) surfaceSupported.add(pointPixels[vertex]);
      surface = new THREE.Mesh(surfaceSmoothed,new THREE.MeshStandardMaterial({
        vertexColors:true,side:THREE.DoubleSide,roughness:1,metalness:0}));
      surface.visible = false; scene.add(surface);
      $('model-mode').disabled = false;
      for (const value of ['original','smoothed']) $('model-mode').querySelector(`[value="${value}"]`).disabled = false;
      $('surface-download').href = base+'surface_smoothed.obj'; $('surface-download').hidden = false;
      modelMode();
    }
    if (cloud && entry.object_shape) {
      const object = entry.object_shape;
      const positions = object.vertices_world_m.flat(), indices = object.faces.flat();
      if (positions.length !== 36 || indices.length !== 42 || !positions.every(Number.isFinite)
          || !indices.every(v=>Number.isInteger(v) && v>=0 && v<12)) throw new Error('추정 형상 데이터가 올바르지 않아요.');
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position',new THREE.Float32BufferAttribute(positions,3)); geometry.setIndex(indices);
      const colors = [], color = new THREE.Color();
      for (let i=0;i<12;i++) { color.set(i<8 ? 0xd7a35c : 0x96b4be); color.toArray(colors,i*3); }
      geometry.setAttribute('color',new THREE.Float32BufferAttribute(colors,3)); geometry.computeVertexNormals();
      inferredShape = new THREE.Mesh(geometry,new THREE.MeshStandardMaterial({vertexColors:true,roughness:1,metalness:0,side:THREE.DoubleSide,flatShading:true}));
      inferredShape.visible = false; scene.add(inferredShape);
      $('model-mode').querySelector('[value="inferred"]').disabled = false; $('model-mode').disabled = false;
      shapePhotograph = shapeImage; $('shape-overlay').disabled = false; $('shape-overlay').checked = true;
      $('shape-legend').hidden = false;
    }
    if (image) {
      photograph = image; $('reference').hidden = false; $('reference-empty').hidden = true;
      $('original-photo').href = base+'camera_rgb.png'; $('original-photo').hidden = false;
      drawReference(); $('colour-mode').querySelector('[value="rgb"]').disabled = !cloud;
      $('colour-mode').value = 'rgb'; colourMode();
    }
    if (cloud) captureView();
  } catch (error) {
    if (version === loadVersion) { resetReference(); status(error.message, true); }
  }
}

async function refresh(autoOpen = false) {
  try {
    const response = await fetch('/api/captures');
    if (!response.ok) throw new Error('캡처 목록을 가져오지 못했어요. 로컬 서버를 확인하세요.');
    entries = await response.json();
    const previous = $('captures').value;
    $('captures').replaceChildren(new Option(entries.length ? '캡처 선택' : '가져온 캡처가 없어요', ''));
    entries.forEach((entry, index) => $('captures').add(new Option(
      `${index === 0 ? '최신 · ' : ''}${entry.label || '깊이'} · ${(entry.point_count || 0).toLocaleString('ko-KR')}점 · ${entry.capture_id || entry.id}`, entry.id)));
    if (entries.some(entry => entry.id === previous)) $('captures').value = previous;
    if (autoOpen && entries.length) {
      $('captures').value = entries[0].id;
      await openEntry(entries[0]);
    }
  } catch (error) {
    status(error.message + ' PLY 파일은 직접 열 수 있어요.', true);
  }
}

function demo() {
  ++loadVersion;
  const rows = [];
  const add = (x, y, z) => {
    const t = Math.max(0, Math.min(1, (0.8 + z - 0.2) / 4.8));
    rows.push(`${x.toFixed(3)} ${y.toFixed(3)} ${z.toFixed(3)} ${Math.round(255 * (1-t))} ${Math.round(80+150*(1-Math.abs(2*t-1)))} ${Math.round(255*t)}`);
  };
  for (let x = -30; x <= 30; x++) for (let z = -25; z <= 25; z++) {
    const xx = x * 0.02, zz = z * 0.02;
    if (Math.abs(xx) > 0.2 || Math.abs(zz) > 0.16) add(xx, 0, zz);
  }
  for (let x = -10; x <= 10; x++) for (let z = -8; z <= 8; z++) add(x*0.02, 0.26, z*0.02);
  for (let y = 0; y <= 13; y++) {
    for (let x = -10; x <= 10; x++) add(x*0.02, y*0.02, 0.16);
    for (let z = -8; z <= 8; z++) add(0.2, y*0.02, z*0.02);
  }
  const header = `ply\nformat ascii 1.0\nelement vertex ${rows.length}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n`;
  display(new TextEncoder().encode(header + rows.join('\n') + '\n').buffer, '합성 책상 + 상자 (1.2 × 0.26 × 1.0 m)', '합성 예제');
  $('captures').value = '';
}

try {
  const viewport = $('viewport');
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  viewport.prepend(renderer.domElement);
  scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff,0x46576b,1.8));
  const keyLight = new THREE.DirectionalLight(0xffffff,2); keyLight.position.set(2,4,3); scene.add(keyLight);
  camera = new THREE.PerspectiveCamera(45, 1, 0.001, 100);
  camera.position.set(1, 1, 1);
  resetControls();
  const resize = () => {
    renderer.setSize(viewport.clientWidth, viewport.clientHeight, false);
    camera.aspect = viewport.clientWidth / viewport.clientHeight;
    if (captureMode) captureProjection(); else camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(viewport);
  resize();
  renderer.setAnimationLoop(() => renderer.render(scene, camera));
  $('fit').addEventListener('click', () => fit());
  $('top').addEventListener('click', () => fit(true));
  $('capture-view').addEventListener('click',captureView);
  $('focus-selected').addEventListener('click',focusSelected);
  $('colour-mode').addEventListener('change',colourMode);
  $('model-mode').addEventListener('change',modelMode);
  $('wireframe').addEventListener('change',()=>{for (const object of [surface,inferredShape].filter(Boolean)) object.material.wireframe=$('wireframe').checked;});
  $('shape-overlay').addEventListener('change',drawReference);
  $('reference').addEventListener('click',event=>{
    if (!capture || !photograph) return;
    const rect = $('reference').getBoundingClientRect();
    const [u,v] = rotateUV((event.clientX-rect.left)/rect.width,(event.clientY-rect.top)/rect.height,(4-displayTurns(capture.metadata))%4);
    selectPixel(u*capture.metadata.depth_width,v*capture.metadata.depth_height);
  });
  $('reference').addEventListener('keydown',event=>{
    const direction = {ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[event.key];
    if (!direction || !capture || !photograph) return;
    event.preventDefault();
    const m = capture.metadata, p = selectedPixel || [Math.floor(m.depth_width/2),Math.floor(m.depth_height/2)];
    const [u,v] = rotateUV(...direction,(4-displayTurns(m))%4);
    // Rotate a displacement, without the positional translation used by rotateUV.
    const [o1,o2] = rotateUV(0,0,(4-displayTurns(m))%4);
    selectPixel(p[0]+u-o1,p[1]+v-o2);
  });
  $('point-size').addEventListener('input', () => { if (cloud) cloud.material.size = Number($('point-size').value); });
  $('captures').addEventListener('change', () => {
    const entry = entries.find(entry => entry.id === $('captures').value);
    if (entry) openEntry(entry);
  });
  $('refresh').addEventListener('click', () => refresh(!cloud));
  $('demo').addEventListener('click', demo);
  $('file').addEventListener('change', async () => {
    const file = $('file').files[0];
    if (!file) return;
    const version = ++loadVersion;
    try {
      if (file.size > 100_000_000) throw new Error('파일이 너무 커요. 100MB 이하의 PLY를 선택하세요.');
      const buffer = await file.arrayBuffer();
      if (version === loadVersion) display(buffer, file.name, '로컬 PLY');
    } catch (error) { if (version === loadVersion) status(error.message, true); }
    $('file').value = '';
  });
  if (new URLSearchParams(location.search).has('demo')) {
    demo();
    await refresh(false);
  } else {
    await refresh(true);
  }
} catch (error) {
  status(`3D 화면을 시작하지 못했어요: ${error.message}. WebGL을 지원하는 Chrome·Edge에서 다시 열어 주세요.`, true);
}
