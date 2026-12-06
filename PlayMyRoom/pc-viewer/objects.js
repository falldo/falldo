import * as THREE from 'three';
import {OrbitControls} from './vendor/three/OrbitControls.js';
import {PLYLoader} from './vendor/three/PLYLoader.js';
const $=id=>document.getElementById(id), viewport=$('viewport');
const scene=new THREE.Scene();scene.background=new THREE.Color('#0d1723');
const camera=new THREE.PerspectiveCamera(50,1,.01,50);camera.position.set(1,1,1);
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));viewport.append(renderer.domElement);
const controls=new OrbitControls(camera,renderer.domElement);
scene.add(new THREE.HemisphereLight(0xdcecff,0x39424e,2));const light=new THREE.DirectionalLight(0xffffff,2);light.position.set(1,4,3);scene.add(light);
const grid=new THREE.GridHelper(8,80,0x506477,0x253a4e);scene.add(grid);
const group=new THREE.Group();scene.add(group);let meshes=[],data=null,session='',selected=null,cloud=null,review={},version=0;
const labels={box:'상자',cup:'컵',desk:'책상',cabinet:'서랍장',bin:'쓰레기통',book:'책',laptop:'노트북',unknown:'판단 보류'};
new ResizeObserver(()=>{const w=viewport.clientWidth,h=viewport.clientHeight;camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h);}).observe(viewport);
function loop(){requestAnimationFrame(loop);if(!document.hidden)renderer.render(scene,camera);}loop();
function frame(){
 const f=data.frames.find(f=>String(f.sequence)===$('frame').value);if(!f)return;
 $('photo').src=`/api/objects/${session}/${String(f.sequence).padStart(4,'0')}/${$('photo-mode').value}`;
 $('frame-objects').textContent=f.objects.map(p=>`${labels[p.category]||p.category}${p.track_id?' · '+p.track_id:''} (${p.score.toFixed(2)})`).join(' / ');
 $('warning').textContent='점수는 모델의 후보 점수이며 정답 확률이나 3D 측정 정확도가 아닙니다.';
}
function dimensions(m){const d=m.dimensions_m;return d?Object.entries(d).map(([k,v])=>`${{width:'폭',length:'길이',height:'높이',radius:'반지름'}[k]} ${(v*100).toFixed(1)}cm`).join(' · '):'국소 지지면';}
function focus(mesh){const box=new THREE.Box3().setFromObject(mesh);if(box.isEmpty())return;const center=box.getCenter(new THREE.Vector3()),size=box.getSize(new THREE.Vector3());const d=Math.max(.25,size.length()*1.5);controls.target.copy(center);camera.position.copy(center).add(new THREE.Vector3(d*.7,d*.6,d));controls.update();}
function fit(){const box=new THREE.Box3();for(const m of meshes)if(m.visible)box.expandByObject(m);if(box.isEmpty())return;const center=box.getCenter(new THREE.Vector3()),size=box.getSize(new THREE.Vector3()),d=Math.max(.5,size.length());controls.target.copy(center);camera.position.copy(center).add(new THREE.Vector3(d*.65,d*.65,d));grid.position.y=box.min.y-.025;controls.update();}
function visibility(){for(const mesh of meshes)mesh.visible=mesh.userData.accepted||$('rejected').checked;}
function choose(id){selected=meshes.find(m=>m.userData.id===id);$('focus').disabled=!selected;
 const track=data.tracks.find(t=>t.id===id),m=selected?.userData;
 $('detail').textContent=m?`${id} · ${dimensions(m)} · ${m.view_count||0}시점 · 윤곽 오차 중앙값 ${m.median_boundary_px?.toFixed(1)||'—'}px · 실측 미검증${!m.accepted?' · 마스크 일치 기준 미통과':''}`:`${id} · ${track.view_count}시점 후보 연결 · 형상 근거 부족 또는 피팅 실패`;
 const first=track?.observations[0];if(first){$('frame').value=String(first.sequence);frame();}
 for(const mesh of meshes)mesh.material.emissive?.set(mesh===selected?0x243d45:0);
}
async function load(){const mine=++version;session=$('sessions').value;if(!session)return;
 try{const response=await fetch(`/api/objects/${session}/report`,{cache:'no-store'});if(!response.ok)throw Error('분석 결과를 읽지 못했어요');const report=await response.json();if(mine!==version)return;data=report;
 for(const mesh of meshes){group.remove(mesh);mesh.geometry.dispose();mesh.material.dispose();}meshes=[];if(cloud){scene.remove(cloud);cloud.geometry.dispose();cloud.material.dispose();cloud=null;}$('observed').checked=false;
 for(const m of data.meshes){const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(m.vertices_world_m.flat(),3));geo.setIndex(m.faces.flat());geo.computeVertexNormals();const mat=new THREE.MeshStandardMaterial({color:new THREE.Color(...m.color),roughness:.85,side:THREE.DoubleSide,wireframe:!m.accepted,transparent:!m.accepted,opacity:m.accepted?1:.4});const mesh=new THREE.Mesh(geo,mat);mesh.userData=m;group.add(mesh);meshes.push(mesh);}
 visibility();fit();selected=null;$('focus').disabled=true;$('tracks').replaceChildren();review={};
 for(const t of data.tracks){const row=document.createElement('div');row.className='track';const button=document.createElement('button');button.textContent=`${t.id} · ${labels[t.category]} 후보`;button.onclick=()=>choose(t.id);row.append(button);const note=document.createElement('p');note.className='small muted';const m=data.meshes.find(m=>m.id===t.id);note.textContent=`${t.view_count}시점 후보 · 피팅 ${m?.view_count||0}시점 · ${m?.accepted?'마스크 일치 기준 통과 / 실측 미검증':m?'형상 일치 미통과':'형상 근거 부족'}`;row.append(note);const select=document.createElement('select');select.setAttribute('aria-label',t.id+' 분류 검토');for(const [value,label]of Object.entries(labels)){const option=new Option(label,value);select.add(option);}select.value=t.category;select.onchange=()=>{review[t.id]=select.value;};row.append(select);$('tracks').append(row);}
 $('frame').replaceChildren(...data.frames.map(f=>new Option(`장면 ${f.sequence+1}`,String(f.sequence))));frame();const accepted=data.meshes.filter(m=>m.category!=='desk'&&m.accepted).length;
 $('summary').textContent=`${data.frames.length}장 분석 · ${data.tracks.length}개 물체 ID 후보 · ${accepted}개 형태가 마스크 일치 기준 통과`;
 $('detail').textContent='추정 형상과 원본 관측을 비교하세요. 형상 근거가 부족한 물체는 목록에서 확인할 수 있어요.';$('review-download').disabled=false;$('error').textContent='';
 }catch(e){$('error').textContent=e.message;}}
$('sessions').onchange=load;$('frame').onchange=frame;$('photo-mode').onchange=frame;$('fit').onclick=fit;$('focus').onclick=()=>{if(selected)focus(selected);};$('rejected').onchange=visibility;
$('observed').onchange=async()=>{if(cloud){cloud.visible=$('observed').checked;return;}const expected=session;try{const geometry=await new PLYLoader().loadAsync(`/api/objects/${session}/cloud.ply`);if(expected!==session){geometry.dispose();return;}cloud=new THREE.Points(geometry,new THREE.PointsMaterial({vertexColors:true,size:.009,transparent:true,opacity:.45}));cloud.visible=$('observed').checked;scene.add(cloud);}catch(e){$('error').textContent='원본 누적 점군을 읽지 못했어요. export_live_scan.py로 저장할 수 있습니다.';}};
$('review-download').onclick=()=>{const blob=new Blob([JSON.stringify({session_id:session,category_overrides:review,note:'Human review only; geometry not refitted'},null,2)],{type:'application/json'});const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='object-review.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
try{const response=await fetch('/api/objects/sessions');const sessions=await response.json();$('sessions').replaceChildren(...sessions.map(s=>new Option(s.id.slice(0,12)+'…',s.id)));if(sessions.length)await load();else $('summary').textContent='분석한 저장 스캔이 없습니다.';}catch(e){$('error').textContent=e.message;}
