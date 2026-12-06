import assert from 'node:assert/strict';
import {localPoint,rotateUV,rotatedIntrinsics,pixelIndices,displayTurns,floatColors} from '../pc-viewer/capture-math.js';
import {Vector3,Quaternion,Uint8BufferAttribute} from '../pc-viewer/vendor/three/three.core.js';
const m={depth_width:160,depth_height:90,depth_intrinsics_fx_fy_cx_cy:[111,112,79.3,44.4],min_depth_mm:200,max_depth_mm:5000,raw_confidence_threshold:128};
for(let turns=0;turns<4;turns++) {
  const k=rotatedIntrinsics(m,turns);
  for(const [x,y] of [[0,0],[79,44],[159,89],[25,65]]) {
    const point=new Vector3(...localPoint(m,x,y,1234)).applyQuaternion(
      new Quaternion().setFromAxisAngle(new Vector3(0,0,1),-turns*Math.PI/2));
    const actual=[(point.x/-point.z*k.fx+k.cx)/k.w,(k.cy-point.y/-point.z*k.fy)/k.h];
    const expected=rotateUV(x/m.depth_width,y/m.depth_height,turns);
    actual.forEach((v,i)=>assert.ok(Math.abs(v-expected[i])<1e-10,`Projection rotation ${turns}`));
    const inverse=rotateUV(...expected,(4-turns)%4);
    assert.ok(Math.abs(inverse[0]-x/160)<1e-10 && Math.abs(inverse[1]-y/90)<1e-10);
  }
}
assert.equal(displayTurns({texture_to_view_affine:[0,-1,1,1,0,0]}),1);
assert.equal(displayTurns({texture_to_view_affine:[0,1,0,-1,0,1]}),3);
assert.deepEqual(pixelIndices([0,200,1000,5000,5001],[255,127,128,255,255],m,'full'),[1,2,3]);
assert.deepEqual(pixelIndices([0,200,1000,5000,5001],[255,127,128,255,255],m,'filtered'),[2,3]);
const normalized=new Uint8BufferAttribute([255,128,0],3,true);
const colors=floatColors(normalized);
assert.ok(Math.abs(colors[0]-1)<1e-7 && Math.abs(colors[1]-128/255)<1e-7 && colors[2]===0);
colors.set([.25,.5,.75]);
assert.deepEqual([...colors],[.25,.5,.75]);
console.log('PASS: four camera-roll projections, photo-click inverse rotation, display orientation, pixel/point filtering order, normalized PLY colours');
