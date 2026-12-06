"""Check an exported PLY against saved depth, calibration and pose (standard library only)."""
import argparse
import json
import math
from pathlib import Path
import struct


def check(directory, variant="full"):
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    assert metadata.get("projection_intrinsics") == "camera_texture", "Old or unknown intrinsics basis; recapture with updated app"
    filename = {"full": "cloud.ply", "raw": "raw_cloud.ply", "filtered": "filtered_cloud.ply"}[variant]
    lines = (directory / filename).read_text(encoding="utf-8").splitlines()
    assert lines[:2] == ["ply", "format ascii 1.0"], "Unexpected PLY format"
    split = lines.index("end_header")
    declared = int(next(line for line in lines[:split] if line.startswith("element vertex ")).split()[-1])
    rows = [[float(value) for value in line.split()] for line in lines[split + 1:]]
    count_key = {"full": "point_count", "raw": "raw_point_count", "filtered": "filtered_point_count"}[variant]
    assert declared == len(rows) == metadata[count_key], "Vertex count mismatch"
    if variant == "full":
        assert declared > 0, "Full depth is empty"
    assert all(len(row) == 6 and all(math.isfinite(value) for value in row) for row in rows), "Invalid vertex"
    assert all(all(0 <= value <= 255 and value.is_integer() for value in row[3:]) for row in rows), "Invalid color"
    width, height = metadata["depth_width"], metadata["depth_height"]
    raw = (directory / ("depth_mm.bin" if variant == "full" else "raw_depth_mm.bin")).read_bytes()
    assert len(raw) == width * height * 2, "Depth binary size mismatch"
    depths = struct.unpack(f"<{width * height}H", raw)
    confidence = None
    if variant != "full":
        confidence = (directory / "confidence.bin").read_bytes()
        assert len(confidence) == width * height, "Confidence size mismatch"
        # Raw's timestamp can describe an earlier measurement reprojected into this Frame.
        assert metadata.get("raw_confidence_pairing") == "same_arcore_frame" or metadata.get("raw_confidence_timestamps_match"), "No raw/confidence pairing information"
    fx, fy, cx, cy = metadata["depth_intrinsics_fx_fy_cx_cy"]
    tx, ty, tz = metadata["camera_translation_m"]
    qx, qy, qz, qw = metadata["camera_rotation_xyzw"]
    assert abs(qx*qx + qy*qy + qz*qz + qw*qw - 1) < 0.001, "Non-unit rotation"
    assert metadata["units"] == "meters" and metadata["coordinate_system"] == "arcore_world_opengl_y_up"
    index = 0
    max_error = 0
    for pixel, mm in enumerate(depths):
        if variant == "filtered" and confidence[pixel] < metadata["raw_confidence_threshold"]:
            continue
        if not metadata["min_depth_mm"] <= mm <= metadata["max_depth_mm"]:
            continue
        z = mm / 1000
        x, y, z = (pixel % width - cx) * z / fx, -(pixel // width - cy) * z / fy, -z
        # Unit quaternion rotation: v' = v + 2w(q × v) + 2(q × (q × v)).
        ux, uy, uz = qy*z-qz*y, qz*x-qx*z, qx*y-qy*x
        vx, vy, vz = qy*uz-qz*uy, qz*ux-qx*uz, qx*uy-qy*ux
        expected = (x+2*(qw*ux+vx)+tx, y+2*(qw*uy+vy)+ty, z+2*(qw*uz+vz)+tz)
        assert index < len(rows), "Depth contains more valid points than PLY"
        max_error = max(max_error, *(abs(a-b) for a, b in zip(expected, rows[index][:3])))
        index += 1
    assert index == declared, "Filtered depth count mismatch"
    assert max_error < 0.0001, f"Projection or pose mismatch: {max_error} m"
    bounds = [max(row[i] for row in rows) - min(row[i] for row in rows) for i in range(3)] if rows else [0, 0, 0]
    print(f"PASS {variant}: {declared:,} vertices; depth {width}x{height}; reprojection error {max_error:.8f} m")
    print("XYZ extents (m):", ", ".join(f"{value:.4f}" for value in bounds))
    print("This validates file/calibration consistency, not real-world measurement accuracy.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    check(directory)
    if json.loads((directory / "metadata.json").read_text(encoding="utf-8")).get("schema_version", 1) >= 2:
        check(directory, "raw")
        check(directory, "filtered")
