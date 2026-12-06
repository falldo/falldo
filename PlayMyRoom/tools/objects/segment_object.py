"""Local CPU SAM 2.1 segmentation from a point/box prompt. No automatic class detection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
MODEL='facebook/sam2.1-hiera-tiny'
REVISION='de431c4043854a71d8101e17995dfe596bf101a5'


def segment(directory, point, box=None, candidate=None):
    import torch
    from transformers import Sam2Model,Sam2Processor
    directory=Path(directory)
    image_path=directory/'reference_rgb.png'
    image=Image.open(image_path).convert('RGB')
    x,y=point
    if not (0<=x<image.width and 0<=y<image.height):
        raise ValueError('Point outside depth-aligned reference image')
    started=time.perf_counter()
    cache=ROOT/'.local-output/hf-cache'
    kwargs=dict(revision=REVISION,cache_dir=str(cache),token=False,trust_remote_code=False)
    torch.set_num_threads(4)
    processor=Sam2Processor.from_pretrained(MODEL,**kwargs)
    model=Sam2Model.from_pretrained(MODEL,**kwargs,use_safetensors=True).to('cpu').eval()
    loaded=time.perf_counter()
    prompts=dict(input_points=[[[[float(x),float(y)]]]],input_labels=[[[1]]])
    if box is not None: prompts['input_boxes']=[[list(map(float,box))]]
    inputs=processor(images=image,**prompts,return_tensors='pt')
    with torch.inference_mode(): outputs=model(**inputs)
    masks=processor.post_process_masks(outputs.pred_masks.cpu(),inputs['original_sizes'])[0][0].numpy().astype(bool)
    scores=outputs.iou_scores.detach().cpu().numpy().reshape(-1)
    elapsed=time.perf_counter()-loaded
    choices=[]
    for i,(mask,score) in enumerate(zip(masks,scores)):
        area=int(mask.sum())
        acceptable=bool(mask[int(y),int(x)]) and 25<=area<=image.width*image.height*.25
        choices.append(dict(index=i,model_predicted_iou=float(score),pixel_count=area,contains_prompt=bool(mask[int(y),int(x)]),eligible=acceptable))
        Image.fromarray(mask.astype('uint8')*255).save(directory/f'object_mask_candidate_{i}.png')
    if candidate is None:
        eligible=[c for c in choices if c['eligible']]
        if not eligible: raise ValueError('No local object mask passed the size/prompt checks; refine the prompt')
        candidate=max(eligible,key=lambda c:c['model_predicted_iou'])['index']
    if candidate<0 or candidate>=len(masks): raise ValueError('Invalid candidate index')
    mask=masks[candidate]
    rgb=np.array(image)
    overlay=rgb.copy()
    overlay[mask]=(rgb[mask]*.55+np.array([40,220,140])*.45).astype('uint8')
    Image.fromarray(mask.astype('uint8')*255).save(directory/'object_mask.png')
    Image.fromarray(overlay).save(directory/'object_segmentation_overlay.png')
    report=dict(schema_version=1,model_id=MODEL,model_revision=REVISION,device='cpu',threads=4,
        source_rgb_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
        source_metadata_sha256=hashlib.sha256((directory/'metadata.json').read_bytes()).hexdigest(),
        prompt_point_xy=list(map(float,point)),prompt_box_xyxy=box,candidate_index=candidate,candidates=choices,
        load_and_download_seconds=loaded-started,inference_seconds=elapsed,
        semantic_class_inferred=False,method='prompted_segmentation_not_automatic_detection',torch_version=torch.__version__)
    (directory/'object_segmentation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--point',nargs=2,type=float,required=True,metavar=('X','Y'))
    parser.add_argument('--box',nargs=4,type=float)
    parser.add_argument('--candidate',type=int)
    args=parser.parse_args()
    print(json.dumps(segment(args.directory,args.point,args.box,args.candidate),indent=2))
