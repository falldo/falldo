"""Extract sharp native-resolution frames and hold out three for mesh review."""

import argparse
from dataclasses import dataclass
from functools import cache
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Candidate:
    frame: int
    score: float
    jpeg: bytes


def preview(frame):
    width = min(640, frame.shape[1])
    height = round(width * frame.shape[0] / frame.shape[1])
    return cv2.cvtColor(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def scan_candidates(video, fps, check_overlap):
    interval = max(1, round(fps))
    stride = max(1, round(fps / 6))
    windows = {}
    index = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if index % stride == 0:
            second, offset = divmod(index, interval)
            section = offset * 3 // interval if check_overlap else 0
            window = windows.setdefault(second, {})
            score = float(cv2.Laplacian(preview(frame), cv2.CV_32F).var())
            previous = window.get(section)
            if previous is None or score > previous.score:
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise RuntimeError("JPEG encoding failed")
                window[section] = Candidate(index, score, jpeg.tobytes())
        index += 1
    return list(windows.values()), index


def bridge_gaps(primary, candidates):
    """Insert only intermediate observations with verified overlap on both sides."""
    sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=.012)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    available = {item.frame: item for item in candidates}

    @cache
    def features(index):
        rgb = cv2.imdecode(np.frombuffer(available[index].jpeg, np.uint8), cv2.IMREAD_COLOR)
        gray = preview(rgb)
        points, descriptors = sift.detectAndCompute(gray, None)
        return np.array([p.pt for p in points], dtype=np.float32), descriptors, gray.size

    @cache
    def overlap(a, b):
        p, d, area = features(a)
        q, e, other_area = features(b)
        if d is None or e is None or min(len(d), len(e)) < 2:
            return {"matches": 0, "coverage": 0, "connected": False}
        forward = {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(d, e, k=2) if m.distance < .7*n.distance}
        reverse = {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(e, d, k=2) if m.distance < .7*n.distance}
        pairs = [(i, j) for i, j in forward.items() if reverse.get(j) == i]
        if len(pairs) < 16:
            return {"matches": 0, "coverage": 0, "connected": False}
        i, j = np.array(pairs).T
        try:
            _, mask = cv2.findFundamentalMat(p[i], q[j], cv2.USAC_MAGSAC, 1., .999, 10000)
        except cv2.error:
            mask = None
        if mask is None:
            return {"matches": 0, "coverage": 0, "connected": False}
        inside = mask.ravel().astype(bool)
        matches = int(inside.sum())
        coverage = 0.
        if matches >= 3:
            coverage = min(cv2.contourArea(cv2.convexHull(p[i][inside])) / area,
                           cv2.contourArea(cv2.convexHull(q[j][inside])) / other_area)
        return {"matches": matches, "coverage": coverage, "connected": matches >= 16 and coverage >= .08}

    supplemental, checks = [], []
    for start, end in zip(primary, primary[1:]):
        left, right = start.frame, end.frame
        direct = overlap(left, right)
        selected = []
        if not direct["connected"]:
            middle = sorted(frame for frame in available if left < frame < right)
            # The shortest forward chain limits redundant frames and dense reconstruction cost.
            paths = {left: []}
            for target in [*middle, right]:
                options = [path + [target] for source, path in paths.items()
                           if len(path) <= 2 and overlap(source, target)["connected"]]
                if options:
                    paths[target] = min(options, key=len)
            selected = paths.get(right, [])[:-1]
            supplemental.extend(available[index] for index in selected)
        path = [left, *selected, right]
        links = [overlap(a, b) for a, b in zip(path, path[1:])]
        checks.append({"start": left, "end": right, "direct": direct, "added": selected,
                       "links": links, "unresolved": not all(link["connected"] for link in links)})
    return supplemental, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-overlap", action="store_true",
                        help="Check neighboring frames and add verified intermediate views")
    args = parser.parse_args()
    source = args.video.resolve(strict=True)
    video = cv2.VideoCapture(str(source))
    fps = video.get(cv2.CAP_PROP_FPS)
    if not video.isOpened() or not np.isfinite(fps) or fps <= 0:
        raise RuntimeError("OpenCV could not decode the original video")
    try:
        windows, count = scan_candidates(video, fps, args.check_overlap)
    finally:
        video.release()
    if len(windows) < 8:
        raise RuntimeError("Need eight or more one-second intervals")

    held_rows = {len(windows) // 4, len(windows) // 2, len(windows) * 3 // 4}
    best = [max(window.values(), key=lambda item: item.score) for window in windows]
    held = [best[i] for i in sorted(held_rows)]
    primary = [item for i, item in enumerate(best) if i not in held_rows]
    supplemental, checks = [], []
    if args.check_overlap:
        available = [item for i, window in enumerate(windows) if i not in held_rows for item in window.values()]
        supplemental, checks = bridge_gaps(primary, available)

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for folder in ("images", "held"):
        (out / folder).mkdir()
    frames = []
    for role, items in [("primary", primary), ("bridge", supplemental), ("held", held)]:
        for item in items:
            path = out / ("held" if role == "held" else "images") / f"{item.frame:06d}.jpg"
            path.write_bytes(item.jpeg)
            frames.append({"path": path.relative_to(out).as_posix(), "frame": item.frame,
                           "seconds": item.frame / fps, "sharpness": item.score, "role": role})
    with source.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    manifest = {"source_sha256": digest, "fps": fps, "decoded_frames": count, "overlap_checked": args.check_overlap,
                "selection": "sharpest sampled frame in each one-second interval",
                "frames": sorted(frames, key=lambda row: row["frame"]), "overlap_checks": checks}
    (out / "frames.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"{len(primary)} primary, {len(supplemental)} intermediate and {len(held)} held-out images")
    if args.check_overlap:
        print(f"{sum(check['unresolved'] for check in checks)}/{len(checks)} neighboring gaps still lack verified overlap")


if __name__ == "__main__":
    main()
