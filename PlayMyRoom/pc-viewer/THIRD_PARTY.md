# Viewer dependencies

The viewer includes unmodified files from [Three.js r187](https://github.com/mrdoob/three.js/releases/tag/r187), tag commit `7e89746` (release 2026-10-30):

- `build/three.module.js` → `vendor/three/three.module.js`
- `build/three.core.js` → `vendor/three/three.core.js`
- `examples/jsm/controls/OrbitControls.js` → `vendor/three/OrbitControls.js`
- `examples/jsm/loaders/PLYLoader.js` → `vendor/three/PLYLoader.js`
- `LICENSE` → `vendor/three/LICENSE`

Three.js is distributed under the MIT license. Copyright/license headers and its complete license are preserved. No CDN or package installation is needed to run this viewer after checkout. The viewer UI, local capture server and import scripts are project extensions. Three.js provides WebGL rendering, PLY parsing and orbit controls.

Android projection uses the camera/depth coordinate conventions described in [Google's Raw Depth codelab](https://codelabs.developers.google.com/codelabs/arcore-rawdepthapi). This stage uses **automatic smoothed depth**, not the codelab's raw/confidence pipeline. Android sample and SDK license details are recorded separately in [UPSTREAM.md](../android-capture/UPSTREAM.md).

## Wireless live scan (2026-11-24)

The Windows application embeds the existing Three.js DA3 viewer using [pywebview](https://github.com/r0x0r/pywebview) (BSD-3-Clause), Python.NET (MIT), and the local Microsoft Edge WebView2 Runtime. Installed Python dependencies and bundled notices are recorded in `requirements-desktop.txt` and `RoomScan.spec`.

`live.html`, `live.js`, `live.css` and `live_scan.py` are project extensions. Three.js supplies point/instanced-box rendering and orbit controls; NumPy supplies array operations (BSD-3-Clause), and Pillow supplies local image decoding/encoding (HPND). Versions are pinned in `requirements-live.txt`. SAM/Transformers/PyTorch model provenance is maintained in [MODEL_SOURCES.md](../docs/references/model-sources.md). The voxel update, session validation, packet protocol and observed/inferred distinction are project code. Full/Raw/RGB coordinate and timestamp behavior follows the [official ARCore Frame API](https://developers.google.com/ar/reference/java/com/google/ar/core/Frame). Full and current CPU-image timestamps are checked separately from the Frame clock; reprojected Raw is not counted as a new independent observation merely because a frame arrived.

The object review page (`objects.html/js/css`) uses the same local Three.js files to compare project-generated multiview primitives against saved observations. Detector/model provenance is recorded in `docs/references/model-sources.md`; no room photos or model weights are bundled into the tracked viewer assets.

The depth surface comparison page (`fusion.html/js/css`) uses the same Three.js renderer/controls/PLY loader. Its observed surfaces come from Open3D CPU sparse-grid TSDF and project-written evidence filtering; [fusion sources](../docs/references/fusion-sources.md) distinguish library functions from local code. Unlike the object review primitives, this path uses no semantic labels or shape priors.

The local region reviewer (`region.html/js`) also uses the included Three.js renderer, controls and PLY loader. Project code converts Open3D double positions to WebGL Float32 attributes and provides paired cameras and explicit estimate/conflict labels. Its right-hand surface is a conditional cuboid/plane completion using manually reviewed image regions, not a confirmed correction of the observed TSDF. The left-hand baseline uses the same input views. See [candidate and remaining conflict](../docs/history/local-structure-candidate.md); this page bundles no photos or model weights.
