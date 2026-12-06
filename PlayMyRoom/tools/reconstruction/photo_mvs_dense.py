"""Run the pinned OpenMVS CPU stages on a COLMAP undistortion workspace."""

import argparse
import json
from pathlib import Path
import subprocess
import time

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("binaries", type=Path)
    parser.add_argument("--native-resolution", action="store_true", help="Use for small scan JPEGs")
    parser.add_argument("--surface-only", action="store_true",
                        help="Stop after the first mesh for capture comparisons")
    args = parser.parse_args()
    workspace = args.workspace.resolve(strict=True)
    binaries = args.binaries.resolve(strict=True)
    threads = ["--max-threads", "4"]
    resolution = ["--resolution-level", "0"] if args.native_resolution else []
    stages = [
        ("InterfaceCOLMAP", ["-i", "dense", "-o", "scene.mvs", "--image-folder", "images"], "scene.mvs"),
        ("DensifyPointCloud", ["-i", "scene.mvs", "-o", "fused.mvs", *resolution], "fused.ply"),
        ("ReconstructMesh", ["-i", "fused.mvs", "-o", "surface.mvs"], "surface.ply"),
        ("RefineMesh", ["-i", "fused.mvs", "-m", "surface.ply", "-o", "refined.mvs"], "refined.ply"),
        ("TextureMesh", ["-i", "fused.mvs", "-m", "refined.ply", "-o", "textured.mvs", "--export-type", "obj"], "textured.obj"),
    ]
    if args.surface_only:
        stages = stages[:3]
    report = {}
    for name, options, expected in stages:
        command = [str(binaries / (name + ".exe")), *options, *threads]
        print(f"Running {name}", flush=True)
        peak_rss = 0
        start = time.perf_counter()
        with (workspace / (name + "-console.txt")).open("wb") as log:
            process = subprocess.Popen(command, cwd=workspace, stdout=log, stderr=subprocess.STDOUT)
            monitor = psutil.Process(process.pid)
            while process.poll() is None:
                try:
                    memory = monitor.memory_info()
                    peak_rss = max(peak_rss, getattr(memory, "peak_wset", memory.rss))
                except psutil.NoSuchProcess:
                    break
                time.sleep(.15)
            code = process.wait()
        artifact = workspace / expected
        report[name] = {
            "options": [*options, *threads],
            "seconds": time.perf_counter() - start,
            "peak_working_set_bytes_sampled": peak_rss or None,
            "exit_code": code,
            "artifact": expected,
            "artifact_bytes": artifact.stat().st_size if artifact.is_file() else 0,
        }
        (workspace / "mvs.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if code or not report[name]["artifact_bytes"]:
            raise RuntimeError(f"{name} failed or did not produce {expected}. See OpenMVS log in {workspace}")


if __name__ == "__main__":
    main()
