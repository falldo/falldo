import * as THREE from 'three';
import {OrbitControls} from './vendor/three/OrbitControls.js';
import {displayTurns, rotateUV} from './capture-math.js';

const $ = id => document.getElementById(id);
const viewport = $('viewport'), photo = $('photo'), ctx = photo.getContext('2d');
const scene = new THREE.Scene(); scene.background = new THREE.Color('#0d1723');
const camera = new THREE.PerspectiveCamera(55, 1, .02, 40); camera.position.set(1.3, 1.1, 1.5);
const renderer = new THREE.WebGLRenderer({antialias:true}); renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
viewport.append(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = false;
const grid = new THREE.GridHelper(12, 120, '#405872', '#23384c'); scene.add(grid);
scene.add(new THREE.HemisphereLight(0xe9f4ff, 0x48596b, 2.2));
const light = new THREE.DirectionalLight(0xffffff, 2); light.position.set(2, 5, 3); scene.add(light);
const geometry = new THREE.BufferGeometry();
const points = new THREE.Points(geometry, new THREE.PointsMaterial({size:.012, vertexColors:true})); scene.add(points);
const cubes = new THREE.InstancedMesh(new THREE.BoxGeometry(.019, .019, .019), new THREE.MeshLambertMaterial(), 120000);
cubes.count = 0; cubes.frustumCulled = false; scene.add(cubes);
const shape = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({color:0xffae62, transparent:true, opacity:.25, side:THREE.DoubleSide, depthWrite:false}));
shape.visible = false; scene.add(shape);
let shapeEdges = null, status = null, model = null, loadedVersion = -1, session = null;
let pinned = false, picture = null, pictureMeta = null, selected = null, fitted = false, photoKey = '';
let estimating = false;
const poseMarker = new THREE.AxesHelper(.13); scene.add(poseMarker); poseMarker.visible = false;

new ResizeObserver(() => {
  const w = viewport.clientWidth, h = viewport.clientHeight;
  camera.aspect = w/h; camera.updateProjectionMatrix(); renderer.setSize(w,h);
}).observe(viewport);
function render() { requestAnimationFrame(render); if (!document.hidden) renderer.render(scene,camera); }
render();

async function request(url, options) {
  const response = await fetch(url, {cache:'no-store', ...options});
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || `응답 ${response.status}`);
  return value;
}

function clearSession() {
  fitted = false; model = null; picture?.close(); picture = null; pictureMeta = null; selected = null; photoKey = '';
  geometry.setAttribute('position',new THREE.Float32BufferAttribute([],3));
  geometry.setAttribute('color',new THREE.Float32BufferAttribute([],3));
  cubes.count = 0; shape.visible = false; if (shapeEdges) shapeEdges.visible = false;
  ctx.clearRect(0,0,photo.width,photo.height); $('estimate').disabled = true; $('download').disabled = true;
  $('empty').hidden = false; $('selected').textContent = '선택한 위치 없음';
  $('shape-focus').disabled = true; poseMarker.visible = false;
  pinned = false; $('pause').textContent = '사진 고정 · 상자 선택'; $('pause').setAttribute('aria-pressed','false');
}

function updateModel(next) {
  model = next;
  const pos = new Float32Array(next.positions), rgb = new Float32Array(pos.length);
  const color = new THREE.Color(), matrix = new THREE.Matrix4();
  const evidence = $('color-mode').value === 'evidence';
  for (let i=0;i<pos.length/3;i++) {
    if (evidence) color.set(next.raw_evidence[i] ? '#66daca' : '#7f8b9d');
    else color.setRGB(next.colors[i*3]/255,next.colors[i*3+1]/255,next.colors[i*3+2]/255,THREE.SRGBColorSpace);
    rgb.set([color.r,color.g,color.b],i*3);
    // Cubes show occupied grid cells; the point view shows the weighted observed positions.
    matrix.makeTranslation(...Array.from(pos.subarray(i*3,i*3+3),v => (Math.floor(v/next.voxel_m)+.5)*next.voxel_m));
    cubes.setMatrixAt(i,matrix); cubes.setColorAt(i,color);
  }
  cubes.count = pos.length/3; cubes.instanceMatrix.needsUpdate = true;
  if(cubes.instanceColor) cubes.instanceColor.needsUpdate = true;
  geometry.setAttribute('position',new THREE.BufferAttribute(pos,3));
  geometry.setAttribute('color',new THREE.BufferAttribute(rgb,3)); geometry.computeBoundingSphere();
  $('empty').hidden = pos.length>0; $('download').disabled = !pos.length;
  if (next.shape) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position',new THREE.Float32BufferAttribute(next.shape.box_vertices_world_m.flat(),3));
    geo.setIndex(next.shape.faces.slice(0,12).flat()); geo.computeVertexNormals();
    shape.geometry.dispose(); shape.geometry = geo;
    if (shapeEdges) { scene.remove(shapeEdges); shapeEdges.geometry.dispose(); shapeEdges.material.dispose(); }
    shapeEdges = new THREE.LineSegments(new THREE.EdgesGeometry(geo),new THREE.LineBasicMaterial({color:0xffae62})); scene.add(shapeEdges);
  }
  updateVisibility();
  $('shape-focus').disabled = !next.shape;
  if (!fitted && pos.length) { fit(); fitted=true; }
}

function updateVisibility() {
  points.visible = $('representation').value === 'points'; cubes.visible = !points.visible;
  shape.visible = !!model?.shape && $('show-shape').checked;
  if (shapeEdges) shapeEdges.visible = shape.visible;
}
function fit(top=false) {
  if (!model?.positions.length) return;
  const box = new THREE.Box3().setFromBufferAttribute(geometry.getAttribute('position'));
  const center = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3());
  const distance = Math.max(.4, size.length()*.9);
  controls.target.copy(center);
  camera.position.copy(center).add(top ? new THREE.Vector3(.001,distance,.001) : new THREE.Vector3(distance*.7,distance*.6,distance*.8));
  grid.position.y = box.min.y-.02; controls.update();
}
$('fit').onclick = () => fit(); $('top').onclick = () => fit(true);
$('shape-focus').onclick = () => {
  if(!model?.shape) return;
  shape.geometry.computeBoundingBox();
  const box=shape.geometry.boundingBox, center=box.getCenter(new THREE.Vector3());
  const distance=Math.max(.22,box.getSize(new THREE.Vector3()).length()*1.8);
  controls.target.copy(center);camera.position.copy(center).add(new THREE.Vector3(distance*.7,distance*.65,distance));controls.update();
};
$('representation').onchange = updateVisibility; $('show-shape').onchange = updateVisibility;
$('color-mode').onchange = () => { if(model) updateModel(model); };

function drawPhoto() {
  if(!picture || !pictureMeta) return;
  const turns = displayTurns(pictureMeta);
  photo.width = turns%2 ? picture.height : picture.width;
  photo.height = turns%2 ? picture.width : picture.height;
  ctx.save(); ctx.translate(photo.width/2,photo.height/2); ctx.rotate(turns*Math.PI/2);
  ctx.drawImage(picture,-picture.width/2,-picture.height/2); ctx.restore();
  if(selected) {
    const [u,v] = rotateUV(selected[0]/picture.width,selected[1]/picture.height,turns);
    const x = u*photo.width, y = v*photo.height;
    ctx.strokeStyle = '#ff63c5'; ctx.lineWidth = 3; ctx.beginPath();
    ctx.moveTo(x-10,y); ctx.lineTo(x+10,y); ctx.moveTo(x,y-10); ctx.lineTo(x,y+10); ctx.stroke();
  }
}
$('pause').onclick = () => {
  pinned = !pinned; $('pause').textContent = pinned ? '최신 사진 보기' : '사진 고정 · 상자 선택';
  $('pause').setAttribute('aria-pressed',String(pinned));
  selected = null; $('estimate').disabled = true; $('selected').textContent = '선택한 위치 없음'; drawPhoto();
};
function select(x,y) {
  if(!picture || !pinned) { $('selected').textContent='먼저 ‘사진 고정 · 상자 선택’을 눌러 주세요'; return; }
  selected = [Math.max(0,Math.min(picture.width-1,x)),Math.max(0,Math.min(picture.height-1,y))];
  $('selected').textContent = `고정 사진 ${pictureMeta.sequence+1} · 선택 (${Math.round(selected[0])}, ${Math.round(selected[1])})`;
  $('estimate').disabled = estimating; drawPhoto();
}
photo.onclick = event => {
  const rect = photo.getBoundingClientRect();
  const [u,v] = rotateUV((event.clientX-rect.left)/rect.width,(event.clientY-rect.top)/rect.height,(4-displayTurns(pictureMeta))%4);
  if(picture) select(u*picture.width,v*picture.height);
};
photo.onkeydown = event => {
  if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(event.key) || !picture || !pinned) return;
  event.preventDefault();
  const direction = {ArrowLeft:[-4,0],ArrowRight:[4,0],ArrowUp:[0,-4],ArrowDown:[0,4]}[event.key];
  const turns = displayTurns(pictureMeta), [u,v] = rotateUV(...(selected ? [selected[0]/picture.width,selected[1]/picture.height] : [.5,.5]),turns);
  const [a,b] = rotateUV(u+direction[0]/photo.width,v+direction[1]/photo.height,(4-turns)%4);
  select(a*picture.width,b*picture.height);
};
$('estimate').onclick = async () => {
  if(!selected || !pictureMeta) return;
  estimating=true; $('estimate').disabled=true; $('error').textContent='';
  try {
    await request('/api/live/shape',{method:'POST',headers:{'Content-Type':'application/json','X-Room-Viewer':'1'},
      body:JSON.stringify({sequence:pictureMeta.sequence,session_id:pictureMeta.session_id,point:selected})});
  } catch(error) { $('error').textContent=error.message; estimating=false; $('estimate').disabled=false; }
};

$('download').onclick = () => {
  if(!model) return;
  let ply=`ply\nformat ascii 1.0\ncomment live_voxel_observations units=m Y_up not_inferred_shapes\nelement vertex ${model.positions.length/3}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n`;
  for(let i=0;i<model.positions.length;i+=3) ply+=`${model.positions.slice(i,i+3).join(' ')} ${model.colors.slice(i,i+3).join(' ')}\n`;
  const url=URL.createObjectURL(new Blob([ply],{type:'application/octet-stream'}));
  const anchor=document.createElement('a'); anchor.href=url; anchor.download=`live-${model.session_id}.ply`; anchor.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
};

async function poll() {
  try {
    if(document.hidden) return;
    status = await request('/api/live/status');
    $('address').textContent=status.connection.url; $('pair-code').textContent=status.connection.token;
    const current=status.session, age=current ? Math.max(0,Date.now()/1000-current.received_at) : null;
    const nextSession=current?.session_id || null;
    if(nextSession!==session) { clearSession(); loadedVersion=-1; session=nextSession; }
    $('connection-state').textContent=!current ? '휴대폰을 기다리는 중' : !current.active ? '스캔 종료 · 결과 유지' : age>5 ? '수신이 멈췄어요' : current.frames ? '스캔을 받고 있어요' : '연결됨 · 첫 장면 대기';
    if(current?.latest_input_quality?.usable===false) $('connection-state').textContent='깊이 갱신 불량 · 지도 누적 제외';
    $('frames').textContent=current?.frames.toLocaleString() || '0';
    $('voxels').textContent=status.voxels.toLocaleString(); $('raw-count').textContent=status.raw_voxels.toLocaleString();
    $('age').textContent=age===null ? '—' : `${age.toFixed(1)}초 전`;
    $('session-note').textContent=current ? `${current.reason}${age>5&&current.active ? ' · 앱 화면·Wi-Fi를 확인해 주세요' : ''}` : '앱에서 무선 스캔을 시작하세요';
    if(current && current.usable_frames!==undefined) $('session-note').textContent+=` · 수신 ${current.frames}장 중 구조용 ${current.usable_frames}장`;
    $('map-note').textContent=`2cm 격자 · 반복 모순으로 제거한 옛 복셀 ${status.removed_voxels.toLocaleString()}개${status.limited ? ' · 지도 크기 한도에 도달했어요' : ''}. 미관측은 빈 공간이 아닙니다. 새 스캔은 별도 지도예요.`;
    estimating=status.shape_job.state==='running'; $('estimate').disabled=estimating||!selected;
    $('shape-status').textContent=status.shape_job.message || '자동 물체 분류가 아닙니다. 상자 형태의 물체 하나를 지정하세요.';
    if(model?.shape && !estimating) {
      const d=model.shape.dimensions_m;
      $('shape-status').textContent+=` · 추정 ${(d.width*100).toFixed(1)} × ${(d.length*100).toFixed(1)} × ${(d.height*100).toFixed(1)}cm (실측 미검증)`;
    }
    if(status.version!==loadedVersion) {
      const next=await request('/api/live/model');
      if(next.session_id===session) { updateModel(next); loadedVersion=next.version; }
    }
    const meta=status.latest_metadata;
    if(meta) {
      poseMarker.position.fromArray(meta.camera_translation_m); poseMarker.quaternion.fromArray(meta.camera_rotation_xyzw); poseMarker.visible=true;
      const key=`${session}:${meta.sequence}`;
      if(!pinned && key!==photoKey) {
        const response=await fetch(`/api/live/photo?session=${encodeURIComponent(session)}&sequence=${meta.sequence}`,{cache:'no-store'});
        if(!response.ok) throw new Error('사진을 받지 못했어요. 다음 갱신에서 다시 시도합니다.');
        const image=await createImageBitmap(await response.blob());
        if(pinned || meta.session_id!==session) image.close();
        else { picture?.close(); picture=image; pictureMeta=meta; selected=null; photoKey=key; drawPhoto(); }
      }
    }
    $('error').textContent='';
  } catch(error) { $('error').textContent=error.message; $('connection-state').textContent='PC 수신기를 확인해 주세요'; }
  finally { setTimeout(poll,750); }
}
poll();
