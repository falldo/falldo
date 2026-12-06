"""Find masks throughout an RGB-D capture without a category list."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from tools.objects.scene_detection import ROOT, SAM, SAM_REVISION


class MaskDiscovery:
    def __init__(self, threads):
        import torch
        from transformers import Sam2Model, Sam2Processor

        torch.set_num_threads(threads)
        self.torch = torch
        options = dict(revision=SAM_REVISION, cache_dir=str(ROOT/'.local-output/hf-cache'),
                       local_files_only=True, trust_remote_code=False)
        self.processor = Sam2Processor.from_pretrained(SAM, **options)
        self.model = Sam2Model.from_pretrained(SAM, use_safetensors=True, **options).eval()

    def discover(self, image):
        """Encode each photograph once and decode automatically sampled points."""
        torch = self.torch
        h, w = image.height, image.width
        nx, ny = max(8, round(w/max(w,h)*16)), max(8, round(h/max(w,h)*16))
        y, x = np.meshgrid((np.arange(ny)+.5)*h/ny, (np.arange(nx)+.5)*w/nx, indexing='ij')
        prompts = np.column_stack((x.ravel(),y.ravel()))
        with torch.inference_mode():
            inputs = self.processor(images=image, input_points=[prompts[:,None].tolist()], return_tensors='pt')
            embeddings = self.model.get_image_embeddings(inputs['pixel_values'])
            candidates = []
            for batch in inputs['input_points'].split(16, dim=1):
                result = self.model(image_embeddings=embeddings, input_points=batch,
                                    input_labels=torch.ones(batch.shape[:-1],dtype=torch.long), multimask_output=True)
                logits = result.pred_masks[0].flatten(0,1)
                scores = result.iou_scores[0].flatten()
                area = (logits > 0).sum(dim=(1,2))
                stability = (logits > .9).sum(dim=(1,2)) / (logits > -.9).sum(dim=(1,2)).clamp(min=1)
                accept = (scores >= .76) & (stability >= .85) & (area >= 35) & (area < logits[0].numel()*.82)
                candidates.extend(zip((scores[accept]*stability[accept]).tolist(), (logits[accept] > 0).numpy()))
        kept, packed = [], []
        for score, mask in sorted(candidates,key=lambda record:-record[0]):
            count = int(mask.sum())
            if any((overlap := int(np.count_nonzero(mask & prev)))/(count+old-overlap) >= .78
                   for prev,old in packed):
                continue
            packed.append((mask,count))
            full = np.asarray(Image.fromarray(mask).resize((w,h),Image.Resampling.NEAREST),bool)
            kept.append((score,full))
        return kept


def record_masks(source, manifest, output, threads):
    selection = json.loads(manifest.read_bytes())
    held = set(selection.get('held', selection['frames'][3::4]))
    output.mkdir(parents=True,exist_ok=True)
    discovery = None
    for key in selection['frames']:
        path = output/f'{key}.npz'
        if key in held or path.exists():
            continue
        if discovery is None:
            discovery = MaskDiscovery(threads)
        start = perf_counter()
        with Image.open(source/selection['rgb'][key]) as photo:
            image = ImageOps.contain(photo.convert('RGB'),(960,960))
        masks = discovery.discover(image)
        staging = path.with_suffix('.tmp')
        with staging.open('wb') as file:
            np.savez_compressed(file, masks=np.asarray([mask for _,mask in masks],bool).reshape(-1,image.height,image.width),
                                scores=np.asarray([score for score,_ in masks]),
                                categories=np.repeat('object',len(masks)))
        staging.replace(path)
        print(key,len(masks),round(perf_counter()-start,1),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source','manifest','output'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--threads',type=int,default=4)
    args = parser.parse_args()
    record_masks(args.source,args.manifest,args.output,args.threads)
