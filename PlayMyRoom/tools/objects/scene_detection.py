"""Local CPU text-guided detection + SAM boundaries, all coordinates returned in native RGB."""
import os
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
from pathlib import Path
import time
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
os.environ.setdefault('HF_HOME',str(ROOT/'.local-output/hf-home'))
os.environ.setdefault('HF_HUB_CACHE',str(ROOT/'.local-output/hf-cache'))
DETECTOR='IDEA-Research/grounding-dino-tiny'
DETECTOR_REVISION='a2bb814dd30d776dcf7e30523b00659f4f141c71'
SAM='facebook/sam2.1-hiera-tiny'
SAM_REVISION='de431c4043854a71d8101e17995dfe596bf101a5'
TEXT='a cardboard box. a drinking cup. a desk. a drawer cabinet. a trash bin. a laptop. a book.'
DEFAULT_LABELS = [('cabinet', 'cabinet'), ('trash', 'bin'), ('laptop', 'laptop'),
                  ('book', 'book'), ('box', 'box'), ('cup', 'cup'), ('desk', 'desk')]


def turns_for(meta):
    a=meta['texture_to_view_affine']
    return int(round(np.arctan2(a[3],a[0])/(np.pi/2)))%4


def rotate_uv(uv,turns):
    uv=np.asarray(uv,dtype=float).copy()
    for _ in range(turns%4): uv=np.column_stack((1-uv[:,1],uv[:,0]))
    return uv


def native_box(box,upright_size,native_size,turns):
    x1,y1,x2,y2=box
    points=np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]])/upright_size
    points=rotate_uv(points,-turns)*native_size
    low=np.maximum(0,points.min(axis=0));high=np.minimum(native_size,points.max(axis=0))
    return np.r_[low,high]


def box_iou(a,b):
    lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:])
    intersection=np.prod(np.maximum(0,hi-lo))
    return intersection/max(1e-6,np.prod(np.subtract(a[2:],a[:2]))+np.prod(np.subtract(b[2:],b[:2]))-intersection)


class SceneDetector:
    def __init__(self):
        import torch
        from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection,Sam2Processor,Sam2Model
        self.torch=torch;torch.set_num_threads(4)
        common=dict(cache_dir=str(ROOT/'.local-output/hf-cache'),token=False,trust_remote_code=False)
        self.processor=AutoProcessor.from_pretrained(DETECTOR,revision=DETECTOR_REVISION,**common)
        self.detector=AutoModelForZeroShotObjectDetection.from_pretrained(DETECTOR,revision=DETECTOR_REVISION,
            use_safetensors=True,disable_custom_kernels=True,**common).to('cpu').eval()
        self.sam_processor=Sam2Processor.from_pretrained(SAM,revision=SAM_REVISION,**common)
        self.sam=Sam2Model.from_pretrained(SAM,revision=SAM_REVISION,use_safetensors=True,**common).to('cpu').eval()

    def detect(self,image,meta,*,text=TEXT,label_map=DEFAULT_LABELS,max_desks=1):
        started=time.perf_counter();turns=turns_for(meta)
        upright=image.rotate(-90*turns,expand=True)
        inputs=self.processor(images=upright,text=text,return_tensors='pt',size={'shortest_edge':640,'longest_edge':960})
        with self.torch.inference_mode(): out=self.detector(**inputs)
        result=self.processor.post_process_grounded_object_detection(out,inputs['input_ids'],threshold=.24,
            text_threshold=.22,target_sizes=[(upright.height,upright.width)])[0]
        labels=result['text_labels'] if 'text_labels' in result else result['labels']
        detections=[]
        for box,score,label in zip(result['boxes'].tolist(),result['scores'].tolist(),labels):
            category=next((category for word,category in label_map if word in label),None)
            if category is None:continue
            native=native_box(box,upright.size,image.size,turns)
            if np.prod(native[2:]-native[:2])<80:continue
            detections.append(dict(category=category,label=label,score=score,box_xyxy=native.tolist()))
        detections.sort(key=lambda x:-x['score']);kept=[]
        for item in detections:
            if any(box_iou(np.array(p['box_xyxy']),np.array(item['box_xyxy']))>(.5 if p['category']==item['category'] else .65) for p in kept):continue
            if sum(p['category']==item['category'] for p in kept)>=(max_desks if item['category']=='desk' else 4):continue
            kept.append(item)
        if not kept:return [],time.perf_counter()-started
        inputs=self.sam_processor(images=image,input_boxes=[[p['box_xyxy'] for p in kept]],return_tensors='pt')
        with self.torch.inference_mode():out=self.sam(**inputs,multimask_output=True)
        masks=self.sam_processor.post_process_masks(out.pred_masks.cpu(),inputs['original_sizes'])[0].numpy().astype(bool)
        scores=out.iou_scores[0].cpu().numpy()
        output=[]
        for item,candidates,qualities in zip(kept,masks,scores):
            x1,y1,x2,y2=np.round(item['box_xyxy']).astype(int)
            eligible=[]
            for index,mask in enumerate(candidates):
                area=int(mask.sum());inside=int(mask[y1:y2,x1:x2].sum())
                if area>=60 and inside/max(area,1)>.7 and area<image.width*image.height*.96:
                    eligible.append((float(qualities[index]),index))
            if not eligible:continue
            quality,index=max(eligible);item.update(mask=candidates[index],sam_score=quality)
            output.append(item)
        return output,time.perf_counter()-started
