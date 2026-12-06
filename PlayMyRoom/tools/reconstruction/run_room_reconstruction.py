"""Run the room-level reconstruction and instance detection in one command."""

import argparse
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault('OMP_NUM_THREADS', '4')

from tools.reconstruction.reconstruct_room_surfaces import reconstruct_prepared, reconstruction_inputs
from tools.objects.segment_room_instances import export_prepared

ROOT = Path(__file__).resolve().parents[2]


def fitting_keys(path):
    selection = json.loads(path.read_bytes())
    held = set(selection.get('held', selection['frames'][3::4]))
    return set(selection['frames']) - held


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('base','source','reader','manifest','output'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--mask-python',type=Path,required=True,help='Python environment with local SAM 2 and PyTorch')
    parser.add_argument('--mask-manifest',type=Path,help='Optional subset of fitting views for mask discovery')
    parser.add_argument('--mask-cache',type=Path,help='Reuse the SAM 2 mask cache for this capture')
    args = parser.parse_args()
    mask_manifest = args.mask_manifest or args.manifest
    keys = fitting_keys(mask_manifest)
    if not keys or not keys.issubset(fitting_keys(args.manifest)):
        parser.error('Mask fitting views must be a nonempty subset of geometry fitting views')
    args.output.mkdir(parents=True,exist_ok=False)
    cache = args.mask_cache or args.output/'masks'
    if any(not (cache/f'{key}.npz').exists() for key in keys):
        subprocess.run([str(args.mask_python.resolve()), '-m', 'tools.objects.discover_room_masks',
                        str(args.source.resolve()), str(mask_manifest.resolve()), str(cache.resolve())],
                       cwd=ROOT, check=True)
    prepared = reconstruction_inputs(args.base,args.source,args.reader,args.manifest)
    meta,training,_,_ = prepared
    geometry = args.output/'geometry'
    reconstruct_prepared(args.base,geometry,prepared)
    export_prepared(args.base,cache,geometry,args.output/'result',meta,
                    [view for view in training if view['key'] in keys])


if __name__=='__main__':
    main()
