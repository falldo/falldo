"""Associate photographed object masks with sparse RGB tracks, then visualize detections."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import pycolmap


def read_observations(model, objects, sequences):
    visible = {}
    support = {}
    detections = {}
    frames = {}
    for seq in sequences:
        name = f"{seq:04d}"
        folder = objects / name
        frame = json.loads((folder / "detections.json").read_bytes())
        image = model.find_image_with_name(f"{name}.jpg")
        observations = [p for p in image.points2D if p.has_point3D()]
        visible[seq] = {p.point3D_id for p in observations}
        pixels = np.floor(np.array([p.xy for p in observations])).astype(int)
        frames[seq] = frame
        for item in frame["objects"]:
            mask = np.asarray(Image.open(folder / item["mask"])) > 0
            key = (seq, item["index"])
            support[key] = {
                point.point3D_id for point, (x, y) in zip(observations, pixels)
                if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x]
            }
            detections[key] = item
    return visible, support, detections, frames


def associate(visible, support):
    edges = []
    for a, b in combinations(visible, 2):
        jointly_seen = visible[a] & visible[b]
        candidates = []
        for left in (key for key in support if key[0] == a):
            for right in (key for key in support if key[0] == b):
                p, q = support[left] & jointly_seen, support[right] & jointly_seen
                overlap = len(p & q)
                if overlap < 5:
                    continue
                iou = overlap / len(p | q)
                if iou >= .6:
                    candidates.append((iou, overlap, left, right))
        best_left, best_right = {}, {}
        for edge in sorted(candidates, reverse=True):
            best_left.setdefault(edge[2], edge)
            best_right.setdefault(edge[3], edge)
        edges.extend(edge for edge in candidates if best_left[edge[2]] == best_right[edge[3]] == edge)

    merged = {key: {key} for key in support}
    accepted = []
    for ratio, n, left, right in sorted(edges, reverse=True):
        a, b = merged[left], merged[right]
        if a is b:
            continue
        if {key[0] for key in a} & {key[0] for key in b}:
            continue
        group = a | b
        for key in group:
            merged[key] = group
        accepted.append({"left": left, "right": right, "shared_points": n, "overlap_iou": ratio})
    groups = sorted({tuple(sorted(group)) for group in merged.values() if len(group) >= 2},
                    key=lambda group: (-len(group), group))
    return groups, accepted


def review(workspace, objects):
    sequences = [6, 9, 10, 12, 13]
    model = pycolmap.Reconstruction(workspace / "sparse/0")
    visible, support, detections, frames = read_observations(model, objects, sequences)
    groups, edges = associate(visible, support)
    rows, group_ids = [], {}
    point_assignments = {}
    for number, group in enumerate(groups, 1):
        track = f"ID{number}"
        labels = Counter(detections[key]["category"] for key in group)
        rows.append({"id": track, "labels": dict(labels), "observations": [
            {"sequence": seq, "mask": idx, "label": detections[seq, idx]["category"],
             "rgb_track_points": len(support[seq, idx])} for seq, idx in group
        ]})
        group_ids.update(dict.fromkeys(group, number))
        votes = Counter(point for key in group for point in support[key])
        for point, count in votes.items():
            if count >= 2:
                point_assignments.setdefault(point, []).append(number)

    palette = np.array([[245, 169, 75], [82, 216, 216], [245, 117, 158], [163, 172, 255],
                        [194, 214, 94], [102, 190, 137], [240, 197, 174]])
    canvas = Image.new("RGB", (360 * len(sequences), 692), "#141d27")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), "Same color and ID = candidate association via shared photo features", fill="white", font_size=22)
    for column, seq in enumerate(sequences):
        folder = objects / f"{seq:04d}"
        native = Image.open(folder / "reference.png").convert("RGB")
        affine = frames[seq]["metadata"]["texture_to_view_affine"]
        turn = int(round(np.arctan2(affine[3], affine[0]) / (np.pi / 2))) % 4
        pixels = np.array(native)
        for (obs_seq, idx), number in group_ids.items():
            if obs_seq != seq:
                continue
            mask = np.asarray(Image.open(folder / detections[seq, idx]["mask"])) > 0
            color = palette[(number - 1) % len(palette)]
            pixels[mask] = .58 * pixels[mask] + .42 * color
        image = Image.fromarray(pixels).rotate(-90 * turn, expand=True)
        layer = ImageDraw.Draw(image)
        for (obs_seq, idx), number in group_ids.items():
            if obs_seq != seq:
                continue
            item = detections[seq, idx]
            mask = Image.open(folder / item["mask"]).rotate(-90 * turn, expand=True)
            x, y, _, _ = mask.getbbox()
            layer.text((x, y), f"ID{number} {item['category']}", font_size=18, fill="white",
                       stroke_width=2, stroke_fill="black")
        image = ImageOps.contain(image, (352, 620))
        draw.text((column * 360 + 9, 45), f"View {seq}", fill="white", font_size=17)
        canvas.paste(image, (column * 360 + 4, 66))
    canvas.save(workspace / "instances.jpg", quality=89)
    unique_points = [(point, ids[0]) for point, ids in sorted(point_assignments.items()) if len(ids) == 1]
    with (workspace / "instance-points.ply").open("w", encoding="ascii") as file:
        file.write(f"ply\nformat ascii 1.0\nelement vertex {len(unique_points)}\n"
                   "property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
                   "property uchar green\nproperty uchar blue\nproperty int instance_id\nend_header\n")
        for point, number in unique_points:
            xyz = model.points3D[point].xyz
            rgb = palette[(number - 1) % len(palette)]
            file.write(" ".join(str(value) for value in [*xyz, *rgb, number]) + "\n")
    (workspace / "instances.json").write_text(json.dumps({
        "tracks": rows, "accepted_links": edges, "total_2d_masks": len(detections),
        "unlinked_2d_masks": len(detections) - len(group_ids), "depth_used_for_id_matching": False,
        "3d_points_by_id": dict(Counter(f"ID{number}" for _, number in unique_points)),
        "disputed_3d_points_excluded": sum(len(ids) > 1 for ids in point_assignments.values()),
    }, indent=2), encoding="utf-8")
    print(f"{len(detections)} masks, {len(group_ids)} linked in {len(groups)} groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("objects", type=Path)
    args = parser.parse_args()
    review(args.workspace, args.objects)
