import * as THREE from 'three';
import { OrbitControls } from './vendor/three/OrbitControls.js';

export function createPreview(viewport) {
  const renderer = new THREE.WebGLRenderer({antialias:true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  viewport.prepend(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#f5f4ef');
  const camera = new THREE.PerspectiveCamera(50, 1, .01, 100);
  const controls = new OrbitControls(camera, renderer.domElement);
  const geometry = new THREE.BufferGeometry();
  scene.add(new THREE.Points(geometry, new THREE.PointsMaterial({size:.014, vertexColors:true})));
  const render = () => renderer.render(scene, camera);
  controls.addEventListener('change', render);
  new ResizeObserver(() => {
    if (!viewport.clientHeight) return;
    camera.aspect = viewport.clientWidth / viewport.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(viewport.clientWidth, viewport.clientHeight);
    render();
  }).observe(viewport);
  let session;
  return {
    update(model) {
      const positions = new THREE.Float32BufferAttribute(model.positions, 3);
      const colors = new Float32Array(model.colors.length);
      const color = new THREE.Color();
      for (let i = 0; i < colors.length; i += 3) {
        color.setRGB(model.colors[i]/255, model.colors[i+1]/255, model.colors[i+2]/255, THREE.SRGBColorSpace);
        color.toArray(colors, i);
      }
      geometry.setAttribute('position', positions);
      geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      geometry.computeBoundingSphere();
      if (session !== model.session_id && positions.count) {
        const radius = Math.max(.3, geometry.boundingSphere.radius);
        controls.target.copy(geometry.boundingSphere.center);
        camera.position.copy(controls.target).addScaledVector(new THREE.Vector3(.9, .7, 1.1), radius * 1.65);
        controls.update();
        session = model.session_id;
      }
      render();
    },
    clear() {
      geometry.setAttribute('position', new THREE.Float32BufferAttribute([], 3));
      geometry.setAttribute('color', new THREE.Float32BufferAttribute([], 3));
      session = undefined;
      render();
    },
  };
}
