import * as THREE from 'three';
import {OrbitControls} from './vendor/three/OrbitControls.js';
import {PLYLoader} from './vendor/three/PLYLoader.js';
import {displayTurns,rotatedIntrinsics} from './capture-math.js';

const $=id=>document.getElementById(id),host=$('viewport');
const scene=new THREE.Scene();scene.background=new THREE.Color('#101923');
const camera=new THREE.PerspectiveCamera(50,1,.01,100);
const renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));host.prepend(renderer.domElement);
scene.add(new THREE.HemisphereLight(0xe9f2ff,0x3e4c5a,2));
const light=new THREE.DirectionalLight(0xffffff,2.2);light.position.set(-2,5,3);scene.add(light);
const photoMaterial=new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide});
const shapeMaterial=new THREE.MeshStandardMaterial({color:'#c9d9e1',roughness:1,metalness:0,flatShading:true,side:THREE.DoubleSide});
let controls,surface,metadata,report,inCapture=false;
const models=new Map(),bounds=new THREE.Box3();
function render(){renderer.render(scene,camera);}
function resetControls(){
  controls?.dispose();controls=new OrbitControls(camera,renderer.domElement);
  controls.enableDamping=false;controls.minDistance=.03;controls.maxDistance=25;
  controls.addEventListener('change',render);
  controls.addEventListener('start',()=>{inCapture=false;camera.updateProjectionMatrix();$('view-title').textContent='자유롭게 회전하는 3D 표면';});
}
resetControls();
function projection(){
  if(!metadata)return;
  const k=rotatedIntrinsics(metadata,displayTurns(metadata)),near=camera.near;
  let left=-k.cx/k.fx*near,right=(k.w-k.cx)/k.fx*near,top=k.cy/k.fy*near,bottom=-(k.h-k.cy)/k.fy*near;
  const aspect=host.clientWidth/host.clientHeight;
  if((right-left)/(top-bottom)<aspect){const pad=((top-bottom)*aspect-(right-left))/2;left-=pad;right+=pad;}
  else{const pad=((right-left)/aspect-(top-bottom))/2;top+=pad;bottom-=pad;}
  camera.projectionMatrix.makePerspective(left,right,top,bottom,near,camera.far);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}
function capture(){
  if(!surface)return;
  const q=new THREE.Quaternion(...metadata.camera_rotation_xyzw).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0,0,1),displayTurns(metadata)*Math.PI/2));
  camera.position.fromArray(metadata.camera_translation_m);camera.quaternion.copy(q);camera.up.set(0,1,0).applyQuaternion(q);
  resetControls();controls.target.copy(camera.position).addScaledVector(new THREE.Vector3(0,0,-1).applyQuaternion(q),1.5);
  controls.update();inCapture=true;projection();$('view-title').textContent='사진의 촬영 시점';render();
}
function fit(top=false){
  if(!surface)return;
  const center=bounds.getCenter(new THREE.Vector3()),span=bounds.getSize(new THREE.Vector3()).length();
  inCapture=false;camera.up.set(0,1,0);camera.fov=50;camera.updateProjectionMatrix();resetControls();
  const front=new THREE.Vector3(0,0,1).applyQuaternion(new THREE.Quaternion(...metadata.camera_rotation_xyzw));
  front.y=0;front.normalize().add(new THREE.Vector3(0,.3,0)).normalize();
  controls.target.copy(center);camera.position.copy(center).add(top?new THREE.Vector3(.001,span*1.1,.001):front.multiplyScalar(span*1.1));
  controls.update();$('view-title').textContent=top?'위에서 본 표면':'전체 3D 표면';render();
}
function material(){
  if(!surface)return;
  surface.material=$('colour').value==='rgb'?photoMaterial:shapeMaterial;
  photoMaterial.wireframe=shapeMaterial.wireframe=$('wireframe').checked;render();
}
function selectModel(){
  const method=$('method').value;if(!models.has(method))return;
  if(surface)scene.remove(surface);surface=new THREE.Mesh(models.get(method),photoMaterial);scene.add(surface);material();
  const r=report.methods[method];$('facts').textContent=`${r.vertices.toLocaleString('ko-KR')}개 정점 · ${r.triangles.toLocaleString('ko-KR')}개 삼각형`;
  $('download').href=`/data/${method}.ply`;
  $('status').textContent=`${$('method').selectedOptions[0].text} · 저장된 삼각형 표면 · 실시간 스캔 갱신 아님`;
  document.documentElement.dataset.loaded=method;render();
}
function orbit(horizontal,vertical=0){
  if(!surface)return;
  inCapture=false;camera.updateProjectionMatrix();
  const rotation=new THREE.Quaternion().setFromUnitVectors(camera.up,new THREE.Vector3(0,1,0));
  const delta=camera.position.clone().sub(controls.target).applyQuaternion(rotation),s=new THREE.Spherical().setFromVector3(delta);
  s.theta+=horizontal;s.phi+=vertical;s.makeSafe();delta.setFromSpherical(s).applyQuaternion(rotation.invert());
  camera.position.copy(controls.target).add(delta);controls.update();$('view-title').textContent='자유롭게 회전하는 3D 표면';
}
function zoom(factor){if(!surface)return;camera.position.sub(controls.target).multiplyScalar(factor).add(controls.target);controls.update();render();}
new ResizeObserver(()=>{renderer.setSize(host.clientWidth,host.clientHeight);camera.aspect=host.clientWidth/host.clientHeight;camera.updateProjectionMatrix();if(inCapture)projection();render();}).observe(host);
$('method').onchange=selectModel;$('colour').onchange=material;$('wireframe').onchange=material;
$('capture').onclick=capture;$('fit').onclick=()=>fit();$('top').onclick=()=>fit(true);
$('left').onclick=()=>orbit(-Math.PI/12);$('right').onclick=()=>orbit(Math.PI/12);
$('zoom-in').onclick=()=>zoom(.8);$('zoom-out').onclick=()=>zoom(1.25);
host.addEventListener('keydown',e=>{
  const actions={ArrowLeft:()=>orbit(-Math.PI/12),ArrowRight:()=>orbit(Math.PI/12),ArrowUp:()=>orbit(0,-Math.PI/12),ArrowDown:()=>orbit(0,Math.PI/12),'+':()=>zoom(.8),'=':()=>zoom(.8),'-':()=>zoom(1.25)};
  if(actions[e.key]){e.preventDefault();actions[e.key]();}
});
async function json(url){const r=await fetch(url,{cache:'no-store'});if(!r.ok)throw Error(`파일 수신 실패 (${r.status})`);return r.json();}
try{
  [report,{metadata}]=await Promise.all([json('/data/report.json'),json('/data/view.json')]);
  await Promise.all(['hybrid','arcore_full'].map(async name=>{
    const geometry=await new PLYLoader().loadAsync(`/data/${name}.ply`);
    // Open3D writes doubles; WebGL vertex buffers need Float32, without changing faces.
    for(const key of ['position','normal']){const a=geometry.getAttribute(key);if(a)geometry.setAttribute(key,new THREE.Float32BufferAttribute(a.array,3));}
    const r=report.methods[name];if(geometry.getAttribute('position').count!==r.vertices||geometry.getIndex()?.count!==r.triangles*3)throw Error('메시 길이가 보고서와 일치하지 않아요.');
    geometry.computeBoundingBox();bounds.union(geometry.boundingBox);models.set(name,geometry);
  }));
  selectModel();capture();document.querySelectorAll('button,select,input').forEach(el=>el.disabled=false);
}catch(error){$('status').textContent=`불러오기 실패: ${error.message} · 페이지를 새로고침해 주세요.`;document.documentElement.dataset.error=error.message;console.error(error);}
