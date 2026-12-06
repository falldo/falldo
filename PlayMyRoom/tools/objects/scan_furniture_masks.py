"""Detect and save furniture regions in calibrated photographs for voxel labelling."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from tools.objects.scene_detection import SceneDetector


def build_masks(source, output, include_distractors=False, *, seat_parts=False, manifest_path=None):
    selection = json.loads((manifest_path or source / 'subset.json').read_bytes())
    holdout = set(selection.get('held', selection['frames'][3::4]))
    output.mkdir(parents=True, exist_ok=True)
    detector = None
    labels = [('bookcase', 'bookcase'), ('bookshelf', 'bookcase'), ('desk', 'desk'), ('chair', 'chair')]
    prompt = 'a bookcase. a bookshelf. a computer desk. an office chair.'
    if seat_parts:
        labels = [('seat', 'seat'), ('cushion', 'seat')]
        prompt = 'a chair seat cushion. the horizontal seat of an office chair.'
    if include_distractors:
        labels += [('window', 'window'), ('blind', 'window'), ('tower', 'computer'),
                   ('washing machine', 'appliance'), ('door', 'door')]
        prompt += ' a window blind. a computer tower. a washing machine. a door.'
    for frame in selection['frames']:
        path = output / f'{frame}.npz'
        if frame in holdout or path.is_file():
            continue
        if detector is None:
            detector = SceneDetector()
        image = ImageOps.contain(Image.open(source / selection['rgb'][frame]).convert('RGB'), (960, 960))
        detections, _ = detector.detect(
            image, {'texture_to_view_affine': [1., 0., 0., 0., 1., 0.]},
            text=prompt, label_map=labels, max_desks=4,
        )
        np.savez_compressed(path, masks=np.array([item['mask'] for item in detections], bool).reshape(-1, image.height, image.width),
                            categories=np.asarray([item['category'] for item in detections], dtype=str),
                            scores=np.array([item['score'] * item['sam_score'] for item in detections]))
        print(frame, [item['category'] for item in detections], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--include-distractors', action='store_true', help='Allow visually similar objects to compete for the labels')
    parser.add_argument('--seat-parts', action='store_true', help='Detect the sitting surface of each chair')
    parser.add_argument('--manifest', type=Path, help='Use an alternate frame selection')
    args = parser.parse_args()
    build_masks(args.source, args.output, args.include_distractors, seat_parts=args.seat_parts,
                manifest_path=args.manifest)
