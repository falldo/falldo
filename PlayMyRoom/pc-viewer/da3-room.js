import * as THREE from 'three';
import { OrbitControls } from './vendor/three/OrbitControls.js';
const $=id=>document.getElementById(id),host=$('viewport');
const renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));host.prepend(renderer.domElement);
const scene=new THREE.Scene();scene.background=new THREE.Color('#f5f4ef');
scene.add(new THREE.HemisphereLight(0xffffff,0xdce2ea,1.0));
const keyLight=new THREE.DirectionalLight(0xffffff,1.65);
keyLight.position.set(0.5,1,1);
scene.add(keyLight);
const camera=new THREE.PerspectiveCamera(50,1,.001,1000);
const monoColor='#adb4bb';
const monoTarget=new THREE.WebGLRenderTarget(1,1,{
  minFilter:THREE.NearestFilter,magFilter:THREE.NearestFilter,
  depthTexture:new THREE.DepthTexture(1,1),
});
const screenScene=new THREE.Scene(),screenCamera=new THREE.Camera();
const monoPass=new THREE.ShaderMaterial({
  uniforms:{
    colorMap:{value:monoTarget.texture},
    depthMap:{value:monoTarget.depthTexture},
    pixelStep:{value:new THREE.Vector2()},
    nearPlane:{value:0.001},farPlane:{value:1000},focusDepth:{value:1},
  },
  depthTest:false,depthWrite:false,
  vertexShader:`
    varying vec2 screenUv;
    void main() {
      screenUv = uv;
      gl_Position = vec4(position.xy, 0.0, 1.0);
    }`,
  fragmentShader:`
    uniform sampler2D colorMap, depthMap;
    uniform vec2 pixelStep;
    uniform float nearPlane, farPlane, focusDepth;
    varying vec2 screenUv;
    float viewDepth(float depth) {
      return nearPlane * farPlane / (farPlane - depth * (farPlane - nearPlane));
    }
    float shadeFromNeighbor(vec2 offset, float logDepth) {
      float depth = texture2D(depthMap, screenUv + offset * pixelStep).r;
      return depth < 1.0 ? max(0.0, logDepth - log2(viewDepth(depth))) : 0.0;
    }
    void main() {
      vec4 color = texture2D(colorMap, screenUv);
      float depth = texture2D(depthMap, screenUv).r;
      if (depth < 1.0) {
        float logDepth = log2(viewDepth(depth));
        // Eye-Dome Lighting emphasizes edges where a closer surface occludes another.
        float edge = shadeFromNeighbor(vec2(1.0, 0.0), logDepth)
                   + shadeFromNeighbor(vec2(-1.0, 0.0), logDepth)
                   + shadeFromNeighbor(vec2(0.0, 1.0), logDepth)
                   + shadeFromNeighbor(vec2(0.0, -1.0), logDepth)
                   + shadeFromNeighbor(vec2(1.0, 1.0), logDepth)
                   + shadeFromNeighbor(vec2(1.0, -1.0), logDepth)
                   + shadeFromNeighbor(vec2(-1.0, 1.0), logDepth)
                   + shadeFromNeighbor(vec2(-1.0, -1.0), logDepth);
        float distanceLight = clamp(1.08 - 0.44 * (logDepth - log2(focusDepth)), 0.72, 1.36);
        color.rgb *= distanceLight * max(0.60, exp(-5.0 * edge));
      }
      gl_FragColor = color;
      #include <colorspace_fragment>
    }`,
});
const compose=new THREE.Mesh(new THREE.PlaneGeometry(2,2),monoPass);
compose.frustumCulled=false;
screenScene.add(compose);
const drawingSize=new THREE.Vector2();
let controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=false;
let cloud,lines,inferredWalls,center=new THREE.Vector3(),span=1,version=0,isVersioned=false,captureView,frontView;
let versions=[],pairedCandidate;
let preferredColorMode='photo';
const versionById=id=>versions.find(method=>method.id===id);
const modelUp=new THREE.Vector3(0,1,0);
const table=Array.from({length:256},(_,i)=>new THREE.Color(i/255,i/255,i/255).convertSRGBToLinear().r);
function colors(bytes){const a=new Float32Array(bytes.length);for(let i=0;i<a.length;i++)a[i]=table[bytes[i]];return a;}
function fit(direction=new THREE.Vector3(1,.6,1)){
  const visibleAngle=Math.atan(Math.tan(THREE.MathUtils.degToRad(camera.fov/2))*Math.min(1,camera.aspect));
  const distance=frontView?.span?frontView.span*.52/Math.sin(visibleAngle):span*1.05;
  camera.position.copy(center).addScaledVector(direction.normalize(),distance);camera.near=Math.max(span/10000,.0001);camera.far=span*100;
  camera.updateProjectionMatrix();controls.target.copy(center);controls.minDistance=span/1000;controls.maxDistance=span*20;controls.update();
}
function render(){
  if($('color-mode').value==='photo'||!cloud){
    renderer.render(scene,camera);
    return;
  }
  renderer.getDrawingBufferSize(drawingSize);
  if(drawingSize.x<1||drawingSize.y<1)return;
  monoTarget.setSize(drawingSize.x,drawingSize.y);
  const radius=2*renderer.getPixelRatio();
  const uniforms=monoPass.uniforms;
  uniforms.pixelStep.value.set(radius/drawingSize.x,radius/drawingSize.y);
  uniforms.nearPlane.value=camera.near;
  uniforms.farPlane.value=camera.far;
  uniforms.focusDepth.value=Math.max(camera.near,camera.position.distanceTo(controls.target));
  renderer.setRenderTarget(monoTarget);
  renderer.render(scene,camera);
  renderer.setRenderTarget(null);
  renderer.render(screenScene,screenCamera);
}
function frontDirection(){
  const forward=frontView?new THREE.Vector3().fromArray(frontView.direction):new THREE.Vector3(0,0,1);
  return forward.projectOnPlane(modelUp).normalize();
}
function setCameraUp(up){
  if(camera.up.distanceToSquared(up)<1e-12)return;
  controls.dispose();
  camera.up.copy(up);
  controls=new OrbitControls(camera,renderer.domElement);
  controls.enableDamping=false;
  controls.addEventListener('change',render);
}
function showPreset(preset){
  setCameraUp(modelUp);
  const front=frontDirection();
  if(preset==='front')return fit(front);
  if(preset==='top')return fit(modelUp.clone().addScaledVector(front,.001));
  if(frontView){
    const side=new THREE.Vector3().crossVectors(modelUp,front);
    return fit(front.addScaledVector(side,.30).addScaledVector(modelUp,.36));
  }
  fit(isVersioned?front.addScaledVector(modelUp,.22):undefined);
}
function showCaptureView(){
  if(!captureView)return;
  setCameraUp(captureView.up?new THREE.Vector3().fromArray(captureView.up).normalize():modelUp);
  camera.position.fromArray(captureView.position);
  controls.target.fromArray(captureView.target);
  controls.update();
  render();
}
function showRenderMode(){
  const mode=$('color-mode').selectedOptions[0].textContent;
  const geometry=cloud.userData.kind;
  $('status').textContent=`${geometry} · ${mode}`;
}
function updateColors(){
  if(!cloud)return;
  const mode=$('color-mode').value;
  const objects=mode==='objects';
  const source=objects?cloud.userData.objectColors:cloud.userData.photoColors;
  if(source!==cloud.userData.activeColors){
    const attribute=cloud.geometry.getAttribute('color');
    attribute.array.set(source);
    attribute.needsUpdate=true;
    cloud.userData.activeColors=source;
  }
  cloud.material.vertexColors=mode!=='mono';
  cloud.material.color.set(mode==='mono'?monoColor:'#ffffff');
  cloud.material.needsUpdate=true;
  $('object-legend').hidden=!objects;
  showRenderMode();
  render();
}
function objectColorsFor(count, runs, objects){
  const neutral=new THREE.Color(monoColor).toArray();
  const palette=new Map(objects.map(object=>[object.id,new THREE.Color(object.color).toArray()]));
  const result=new Float32Array(count*3);
  for(let i=0;i<count;i++) result.set(neutral,i*3);
  for(const [start,end,id] of runs){
    const color=palette.get(id);
    if(!color||!Number.isInteger(start)||!Number.isInteger(end)||start<0||end>count||start>=end)
      throw new Error('물체 태그의 범위가 맞지 않습니다.');
    for(let i=start;i<end;i++) result.set(color,i*3);
  }
  return result;
}
controls.addEventListener('change',render);
new ResizeObserver(()=>{const w=host.clientWidth,h=host.clientHeight;renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix();render();}).observe(host);
function dispose(object){if(!object)return;scene.remove(object);object.geometry.dispose();object.material.dispose();}
function showInferredWallMarkers(points){
  dispose(inferredWalls);
  inferredWalls=undefined;
  $('inferred-wall-control').hidden=!points?.length;
  if(!points?.length)return;
  const geometry=new THREE.BufferGeometry();
  geometry.setAttribute('position',new THREE.Float32BufferAttribute(points.flat(),3));
  const material=new THREE.PointsMaterial({color:'#b65e20',size:5,sizeAttenuation:false,depthTest:false,depthWrite:false});
  inferredWalls=new THREE.Points(geometry,material);
  inferredWalls.renderOrder=2;
  inferredWalls.visible=$('inferred-walls').checked;
  scene.add(inferredWalls);
}
async function buffer(path){const r=await fetch(path);if(!r.ok)throw new Error(`${path}: ${r.status}`);return r.arrayBuffer();}
function versionLabel(method){
  const name=method.displayName??method.label;
  return method.series&&method.revision?`${method.series} v${method.revision} · ${name}`:name;
}
function versionOptions(methods){
  const groups=new Map();
  for(const method of methods){
    const series=method.series??'기타';
    if(!groups.has(series))groups.set(series,[]);
    groups.get(series).push(method);
  }
  return Array.from(groups,([series,items])=>{
    const group=document.createElement('optgroup');
    group.label=series;
    items.sort((a,b)=>(b.revision??0)-(a.revision??0));
    group.append(...items.map(method=>new Option(versionLabel(method),method.id)));
    return group;
  });
}
function sameViewComparison(method){
  const afterLabel=item=>item.referenceComparison?'공식 기준 메시 보기 · 시점 유지':'보정 후 보기 · 시점 유지';
  if(pairedCandidate&&pairedCandidate.baseline===method?.id){
    return {id:pairedCandidate.id,label:afterLabel(pairedCandidate)};
  }
  const baseline=method?.sameView&&versionById(method.baseline);
  if(baseline)return {id:baseline.id,label:method.referenceComparison?'우리 복셀 보기 · 시점 유지':'보정 전 보기 · 시점 유지'};
  const candidate=versions.find(item=>item.sameView&&item.baseline===method?.id);
  if(candidate)return {id:candidate.id,label:afterLabel(candidate)};
  return null;
}
function showVersionDetails(method, result){
  $('version-details').hidden=!method;
  if(!method)return;
  $('version-title').textContent=versionLabel(method);
  const meta=$('version-meta');
  const id=document.createElement('code');
  id.id='version-id';
  id.textContent=method.id;
  meta.replaceChildren(document.createTextNode(`${method.date??'날짜 기록 없음'} · `),id);
  $('version-changes').textContent=method.changes??'변경점 기록이 없습니다.';
  const removed=result.planar_cells_removed;
  const count=Number.isInteger(removed)
    ?`복셀 ${(result.voxel_count+removed).toLocaleString('ko-KR')}개 중 ${removed.toLocaleString('ko-KR')}개를 제거했습니다.`
    :'';
  const outcome=$('version-result');
  outcome.textContent=[count,method.result].filter(Boolean).join(' ');
  outcome.hidden=!outcome.textContent;
  const baseline=versionById(method.baseline);
  $('comparison-base').hidden=!baseline;
  if(baseline){
    $('comparison-link').href=`?version=${encodeURIComponent(baseline.id)}`;
    $('comparison-link').textContent=versionLabel(baseline);
  }
  const fallback=versionById(method.reviewFallback);
  $('review-base').hidden=!fallback;
  if(fallback){
    $('review-link').href=`?version=${encodeURIComponent(fallback.id)}`;
    $('review-link').textContent=`기준 결과로 돌아가기 (${fallback.series} v${fallback.revision})`;
  }
  const comparison=sameViewComparison(method),button=$('compare-version');
  button.hidden=!comparison;
  button.textContent=comparison?.label??'';
  button.disabled=false;
}
async function load(keepView=false){
  const current=++version,method=$('method').value,base=`/data/${method}/`;
  delete document.documentElement.dataset.error;
  $('compare-version').disabled=true;
  $('status').textContent='선택한 3D 결과를 불러오는 중…';
  try{
    const rr=await fetch(base+'viewer.json');if(!rr.ok)throw new Error('결과 파일을 찾지 못했습니다.');const r=await rr.json();
    const names=['points.bin','colors.bin','cameras.bin','camera-colors.bin'];
    if(r.triangles)names.push('triangles.bin');
    const [p,c,l,lc,indices]=await Promise.all(names.map(n=>buffer(base+n)));
    if(current!==version)return;
    const positions=new Float32Array(p),rgb=new Uint8Array(c);
    if(positions.length!==r.points*3||rgb.length!==r.points*3)throw new Error('점군 길이가 맞지 않습니다.');
    dispose(cloud);dispose(lines);
    const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(positions,3));
    const photoColors=colors(rgb);
    geometry.setAttribute('color',new THREE.BufferAttribute(photoColors.slice(),3));
    const appearance={vertexColors:true,color:'#ffffff'};
    if(indices){
      const faces=new Uint32Array(indices);
      if(faces.length!==r.triangles*3||faces.some(index=>index>=r.points))throw new Error('표면 인덱스가 맞지 않습니다.');
      geometry.setIndex(new THREE.BufferAttribute(faces,1));
      geometry.computeVertexNormals();
      cloud=new THREE.Mesh(geometry,new THREE.MeshLambertMaterial({...appearance,side:THREE.DoubleSide}));
    }else{
      cloud=new THREE.Points(geometry,new THREE.PointsMaterial({...appearance,size:Number($('point-size').value),sizeAttenuation:false}));
    }
    cloud.userData.kind=r.structural_surfaces?.length?'구조면과 복셀':r.voxel_count?'복셀':(r.triangles?'삼각형 표면':'점군');
    cloud.userData.photoColors=photoColors;
    cloud.userData.activeColors=photoColors;
    const hasObjects=Boolean(r.object_labels?.length&&r.object_label_runs?.length);
    cloud.userData.objectColors=hasObjects?objectColorsFor(r.points,r.object_label_runs,r.object_labels):null;
    const mode=$('color-mode');
    mode.querySelector('[value=objects]').disabled=!hasObjects;
    mode.value=preferredColorMode==='objects'&&!hasObjects?'mono':preferredColorMode;
    $('object-legend').replaceChildren(...(r.object_labels??[]).map(object=>{
      const item=document.createElement('li'),swatch=document.createElement('span');
      swatch.style.backgroundColor=object.color;
      item.append(swatch,object.name);
      return item;
    }));
    scene.add(cloud);
    const lg=new THREE.BufferGeometry();lg.setAttribute('position',new THREE.BufferAttribute(new Float32Array(l),3));lg.setAttribute('color',new THREE.BufferAttribute(colors(new Uint8Array(lc)),3));
    lines=new THREE.LineSegments(lg,new THREE.LineBasicMaterial({vertexColors:true}));lines.visible=$('cameras').checked;scene.add(lines);
    const detailRepairs=r.detail_repair_centers;
    $('inferred-wall-label').textContent=detailRepairs?'이번에 보정한 복셀 위치 표시':'추정으로 메운 위치 표시';
    showInferredWallMarkers(detailRepairs??r.inferred_surface_centers??r.inferred_wall_centers);
    geometry.computeBoundingBox();geometry.boundingBox.getCenter(center);span=geometry.boundingBox.getSize(new THREE.Vector3()).length();
    modelUp.fromArray(r.display_up??[0,1,0]).normalize();
    frontView=r.front_view;
    if(frontView)center.fromArray(frontView.target);
    captureView=r.capture_view;
    if($('capture-view'))$('capture-view').hidden=!captureView;
    if(!keepView){
      showPreset(frontView?'front':'overview');
      if(r.start_at_capture)showCaptureView();
    }
    $('glb').href=base+'scene.glb';$('ply').href=base+'points.ply';
    const downloadKind=r.structural_surfaces?.length?'구조면과 복셀':r.voxel_count?'복셀':(r.triangles?'표면':'점군');
    $('glb').textContent=`${downloadKind} GLB 저장`;
    $('ply').textContent=`${downloadKind} PLY 저장`;
    $('ply').download=r.triangles?`${method}.ply`:'';
    $('point-size').disabled=Boolean(r.triangles);
    const time=Number.isFinite(r.inference_seconds)?` · 추론 ${r.inference_seconds.toFixed(1)}초`:'';
    if(r.structural_surfaces?.length){
      const inferred=r.inferred_surface_centers?.length??0;
      $('facts').textContent=`구조면 ${r.structural_surfaces.length}개 · 추정 ${inferred.toLocaleString('ko-KR')}칸`;
    }else if(r.voxel_count)$('facts').textContent=`${r.voxel_count.toLocaleString('ko-KR')}개 복셀`;
    else $('facts').textContent=r.triangles?`${r.triangles.toLocaleString('ko-KR')}개 삼각형`:`${r.points.toLocaleString('ko-KR')}개 점${time}`;
    const note=$('geometry-note');
    if(note)note.textContent=r.surface_note??(r.triangles
      ?'공식 점군에서 연결할 수 있는 이웃 점으로 표면을 만들었습니다. 큰 공백은 남겨 뒀습니다.'
      :'사진 색상이 입혀진 점군입니다. 단색으로 전환해 윤곽과 깊이를 볼 수 있습니다.');
    showVersionDetails(versionById(method),r);
    updateColors();
    document.documentElement.dataset.loaded=method;render();
  }catch(e){
    if(current!==version)return;
    $('status').textContent=`불러오기 실패: ${e.message}`;document.documentElement.dataset.error=e.message;
  }
}
function selectVersion(id,keepView=false){
  $('method').value=id;
  if(isVersioned){
    const url=new URL(window.location.href);
    url.searchParams.set('version',id);
    history.replaceState(null,'',url);
  }
  return load(keepView);
}
$('method').addEventListener('change',()=>{
  pairedCandidate=undefined;
  selectVersion($('method').value);
});
$('compare-version').addEventListener('click',()=>{
  const method=versionById(document.documentElement.dataset.loaded);
  const comparison=sameViewComparison(method);
  if(method?.sameView&&comparison?.id===method.baseline)pairedCandidate=method;
  if(comparison)selectVersion(comparison.id,true);
});
$('fit').addEventListener('click',()=>showPreset('overview'));
$('top').addEventListener('click',()=>showPreset('top'));
$('front').addEventListener('click',()=>showPreset('front'));
$('capture-view')?.addEventListener('click',showCaptureView);
$('point-size').addEventListener('input',()=>{if(cloud?.isPoints)cloud.material.size=Number($('point-size').value);render();});
$('cameras').addEventListener('change',()=>{if(lines)lines.visible=$('cameras').checked;render();});
$('inferred-walls').addEventListener('change',()=>{if(inferredWalls)inferredWalls.visible=$('inferred-walls').checked;render();});
$('color-mode').addEventListener('change',event=>{
  preferredColorMode=event.target.value;
  updateColors();
});
async function start(){
  const embedded=window.parent!==window;
  document.body.classList.toggle('embedded',embedded);
  const response=await fetch('/data/viewer-config.json',{cache:'no-store'}).catch(()=>null);
  if(response?.ok){
    const config=await response.json();
    const catalogue=await fetch('/da3-version-history.json',{cache:'no-store'})
      .then(response=>response.ok?response.json():{}).catch(()=>({}));
    versions=config.methods.map(method=>({...catalogue[method.id],...method}));
    document.title=config.title;
    document.querySelector('header h1').textContent=config.title;
    document.querySelector('header p.muted').textContent='ROOM CAPTURE / DA3';
    document.querySelector('header > p').textContent=config.subtitle;
    document.querySelector('label[for="method"]').textContent='결과 버전';
    document.querySelector('aside details').hidden=true;
    document.querySelector('aside > p:last-child').textContent='버전마다 촬영 범위와 축척이 다를 수 있습니다.';
    $('method').replaceChildren(...versionOptions(versions));
    const requested=new URLSearchParams(location.search).get('version');
    const selection=versionById(requested)??versionById(config.latest)??versions[0];
    $('method').value=selection.id;
    isVersioned=true;
    if(config.comparison){
      const a=document.createElement('a');
      a.href='/data/held-view-comparison.jpg';a.textContent='우리 스캔의 원본 사진 비교';
      const links=document.createElement('p');
      const latest=document.createElement('a');
      latest.href=embedded?'/da3-room.html':'/';latest.textContent='최신 결과 열기';
      links.append(latest,document.createTextNode(' · '),a);
      $('facts').after(links);
    }
  }
  await load();
}
start().catch(e=>{$('status').textContent=`불러오기 실패: ${e.message}`;});
