"""Check seeded instance tracking on the same five photos as the RGB-track review."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import Sam2VideoModel, Sam2VideoProcessor

from tools.objects.scene_detection import ROOT, SAM, SAM_REVISION, turns_for


def run(objects, output):
    torch.set_num_threads(4)
    sequences = [6, 9, 10, 12, 13]
    # Manually reviewed detections in the first image. Subsequent masks are predictions.
    seeds = [(0, "laptop", [247, 174, 73]), (1, "desk box", [89, 217, 202]),
             (2, "pink bin", [248, 113, 156]), (9, "book A", [152, 173, 251]),
             (10, "book B", [178, 213, 91])]
    images = [Image.open(objects / f"{seq:04d}" / "reference.png").convert("RGB") for seq in sequences]
    masks = [np.asarray(Image.open(objects / "0006" / f"mask-{idx}.png")) > 0 for idx, _, _ in seeds]
    config = dict(revision=SAM_REVISION, cache_dir=str(ROOT / ".local-output/hf-cache"),
                  local_files_only=True, token=False)
    model = Sam2VideoModel.from_pretrained(SAM, **config).eval()
    processor = Sam2VideoProcessor.from_pretrained(SAM, **config)
    session = processor.init_video_session(video=images, inference_device="cpu")
    processor.add_inputs_to_inference_session(session, 0, list(range(1, 1 + len(seeds))), input_masks=masks)
    output.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (360 * len(sequences), 736), "#141d27")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 12), "SAM 2.1 video tracking · first view seeds, then the same five IDs", fill="white", font_size=21)
    for i, (_, name, color) in enumerate(seeds):
        draw.text((15 + i * 158, 42), f"{i+1} · {name}", fill=tuple(color), font_size=16)
    rows = []
    start = time.perf_counter()
    with torch.inference_mode():
        for result in model.propagate_in_video_iterator(session, start_frame_idx=0):
            index = result.frame_idx
            seq = sequences[index]
            native = np.array(images[index])
            shape = [list(native.shape[:2])]
            predictions = processor.post_process_masks([result.pred_masks.cpu()], shape, binarize=True)[0]
            binary = predictions.reshape(len(seeds), *native.shape[:2]).numpy().astype(bool)
            items = []
            for i, (_, name, color) in enumerate(seeds):
                mask = binary[i]
                native[mask] = .55 * native[mask] + .45 * np.array(color)
                Image.fromarray(mask).save(output / f"{seq:04d}-id{i+1}.png")
                items.append({"id": i+1, "name_from_seed_review": name, "mask_pixels": int(mask.sum())})
            meta = json.loads((objects / f"{seq:04d}/detections.json").read_bytes())["metadata"]
            turn = turns_for(meta)
            image = Image.fromarray(native).rotate(-90 * turn, expand=True)
            draw.text((index * 360 + 10, 66), f"View {seq}", fill="white", font_size=16)
            sheet.paste(image, (index * 360, 89))
            rows.append({"sequence": seq, "objects": items})
            print(f"Tracked {seq}: {[x['mask_pixels'] for x in items]}", flush=True)
    sheet.save(output / "tracking.jpg", quality=90)
    (output / "tracking.json").write_text(json.dumps({
        "seconds": time.perf_counter() - start, "device": "cpu", "seed_view": 6,
        "seed_masks": [seed[0] for seed in seeds], "frames": rows,
        "automatic_discovery": False, "depth_used": False,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objects", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.objects, args.output)
