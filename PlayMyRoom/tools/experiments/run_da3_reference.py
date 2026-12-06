"""P0: pinned Small on the two upstream SOH photographs, without private scan inputs."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]


def run():
    os.environ['MPLCONFIGDIR']=str(ROOT/'.local-output/da3-mpl-cache')
    os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1';os.environ['OMP_NUM_THREADS']='4'
    source=ROOT/'.local-output/da3-source';sys.path.insert(0,str(source/'src'))
    import numpy as np
    import torch
    import trimesh
    from PIL import Image
    from depth_anything_3.api import DepthAnything3
    from depth_anything_3.utils.export.glb import export_to_glb
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    photos=sorted((source/'assets/examples/SOH').glob('*.png'))
    if len(photos)!=2:raise ValueError('Expected the two shipped upstream SOH photographs')
    out=ROOT/'.local-output/mesh-reference-control/soh-small';out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();model=DepthAnything3.from_pretrained(str(ROOT/'.local-output/da3-model'),local_files_only=True).to('cpu').eval()
    load=time.perf_counter()-start;start=time.perf_counter()
    prediction=model.inference([str(p) for p in photos],process_res=504,infer_gs=False)
    elapsed=time.perf_counter()-start
    arrays={n:np.asarray(getattr(prediction,n)) for n in ['depth','conf','intrinsics','extrinsics','processed_images']}
    assert all(np.isfinite(a).all() for a in arrays.values()) and (arrays['depth']>0).all()
    np.savez_compressed(out/'prediction.npz',**arrays)
    export_to_glb(prediction,str(out),show_cameras=True)
    scene=trimesh.load(out/'scene.glb',force='scene');assert np.isfinite(scene.bounds).all()
    images=[]
    for i in range(2):
        rgb=Image.fromarray(arrays['processed_images'][i]);rgb.thumbnail((504,378));images.append(rgb)
    preview=Image.new('RGB',(sum(im.width for im in images),max(im.height for im in images)))
    x=0
    for im in images:preview.paste(im,(x,0));x+=im.width
    preview.save(out/'input-pair.jpg')
    report=dict(status='official_two_view_small_inference_and_glb_reopen_passed',model='DA3-Small',device='cpu',threads=4,
                model_load_seconds=load,inference_seconds=elapsed,depth_shape=list(arrays['depth'].shape),
                inputs=[dict(path=str(p.relative_to(source)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in photos],
                official_web_demo_reproduced=False,physical_accuracy_verified=False,mesh_generated=False,
                note='No GT pose/depth provided for the shipped SOH pair; this is a reference execution control, not a clean-room mesh quality pass.')
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':run()
