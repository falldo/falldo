"""Choose additional camera views that are far from the current training coverage."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np


def select(shots, training_names, reserved_names, count):
    available = sorted(shots)
    poses = np.stack([shots[name].qvec2rotmat() for name in available])
    positions = np.stack([-shots[name].tvec @ pose for name,pose in zip(available,poses)])
    directions = poses[:,2]
    # Treat turning around in place as a new view of the room, while still
    # favoring actual viewpoint changes over near-identical video frames.
    descriptor = np.column_stack((positions,.65*directions))
    known = [i for i,name in enumerate(available) if name in training_names]
    if not known:
        raise ValueError('Provide at least one fitting camera in the source sequence')
    distances = np.linalg.norm(descriptor[:,None]-descriptor[known],axis=2).min(axis=1)
    blocked = np.array([name in training_names or name in reserved_names for name in available])
    chosen = []
    for _ in range(min(count,int((~blocked).sum()))):
        index = int(np.argmax(np.where(blocked,-1.,distances)))
        chosen.append(available[index])
        blocked[index] = True
        distances = np.minimum(distances,np.linalg.norm(descriptor-descriptor[index],axis=1))
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source','reader','manifest','output'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--count',type=int,default=32)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('colmap_reader',args.reader)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    path = args.source/'merge_dslr_iphone/colmap/sparse_render_rgb/images.bin'
    shots = {frame.name:frame for frame in reader.read_images_binary(path).values() if frame.name.startswith('iphone/')}
    manifest = json.loads(args.manifest.read_bytes())
    def image_name(key):
        return manifest['rgb'][key].split('/images/',1)[1]
    reserved = {image_name(key) for key in manifest['held']}
    fitting = {image_name(key) for key in manifest['frames']}-reserved
    chosen = select(shots,fitting,reserved,args.count)
    args.output.write_text(json.dumps([Path(name).stem for name in chosen]),encoding='utf-8')
    print('Selected',len(chosen),'unrepresented views')


if __name__=='__main__':
    main()
