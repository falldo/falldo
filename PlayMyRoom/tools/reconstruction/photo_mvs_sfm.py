"""Run COLMAP's CPU stages and export the calibrated images for OpenMVS."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import pycolmap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    images = args.images.resolve(strict=True)
    output = args.output.resolve()
    names = sorted(path.name for path in images.glob("*.jpg"))
    if len(names) < 3:
        parser.error("Provide a folder with at least three JPEGs")
    output.mkdir(parents=True, exist_ok=False)
    sparse = output / "sparse"
    sparse.mkdir()
    database = output / "database.db"
    stages = {}

    start = time.perf_counter()
    pycolmap.extract_features(
        database, images, names,
        extraction_options=pycolmap.FeatureExtractionOptions(num_threads=4, max_image_size=2400),
        device=pycolmap.Device.cpu,
    )
    stages["features_s"] = time.perf_counter() - start
    start = time.perf_counter()
    pycolmap.match_exhaustive(
        database,
        matching_options=pycolmap.FeatureMatchingOptions(num_threads=4),
        device=pycolmap.Device.cpu,
    )
    stages["matching_s"] = time.perf_counter() - start
    start = time.perf_counter()
    models = pycolmap.incremental_mapping(
        database, images, sparse, options=pycolmap.IncrementalPipelineOptions(num_threads=4),
    )
    if not models:
        raise RuntimeError("COLMAP found no registered scene")
    model_id, model = max(models.items(), key=lambda entry: entry[1].num_reg_images())
    stages["mapping_s"] = time.perf_counter() - start
    start = time.perf_counter()
    pycolmap.undistort_images(output / "dense", sparse / str(model_id), images, num_threads=4)
    stages["undistortion_s"] = time.perf_counter() - start
    report = {
        "colmap_version": pycolmap.__version__,
        "input_sha256": {name: hashlib.sha256((images / name).read_bytes()).hexdigest() for name in names},
        "registered_images": sorted(model.images[i].name for i in model.reg_image_ids()),
        "points": model.num_points3D(),
        "mean_reprojection_px": model.compute_mean_reprojection_error(),
        "stages": stages,
    }
    (output / "sfm.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
