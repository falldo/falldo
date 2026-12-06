package com.google.ar.core.examples.java.helloar;

import android.media.Image;
import com.google.ar.core.Pose;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import org.json.JSONException;
import org.json.JSONObject;

/** Copies paired raw/confidence images. The threshold is a comparison setting, not accuracy proof. */
final class RawDepthComparison {
  static final int CONFIDENCE_THRESHOLD = 128;
  private final DepthPointProjector.Result raw;
  private final DepthPointProjector.Result filtered;
  private final byte[] confidence;
  private final float[] rawWorld;
  private final float[] filteredWorld;
  private final long rawTimestamp;
  private final long confidenceTimestamp;

  RawDepthComparison(Image image, Image confidenceImage, Pose pose, int width, int height,
      float fx, float fy, float cx, float cy, int minMm, int maxMm) {
    if (image.getWidth() != width || image.getHeight() != height
        || confidenceImage.getWidth() != width || confidenceImage.getHeight() != height) {
      throw new IllegalArgumentException("Full/raw/confidence dimensions differ");
    }
    Image.Plane plane = image.getPlanes()[0];
    raw = DepthPointProjector.project(plane.getBuffer(), width, height,
        plane.getRowStride(), plane.getPixelStride(), fx, fy, cx, cy, minMm, maxMm);
    Image.Plane cp = confidenceImage.getPlanes()[0];
    ByteBuffer pixels = cp.getBuffer().duplicate();
    int base = pixels.position();
    confidence = new byte[width * height];
    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        confidence[y * width + x] = pixels.get(base + y * cp.getRowStride() + x * cp.getPixelStride());
      }
    }
    ByteBuffer masked = DepthPointProjector.filterConfidence(raw.depthMillimeters, confidence, CONFIDENCE_THRESHOLD);
    filtered = DepthPointProjector.project(masked, width, height, width * 2, 2,
        fx, fy, cx, cy, minMm, maxMm);
    rawWorld = world(pose, raw.cameraPoints);
    filteredWorld = world(pose, filtered.cameraPoints);
    rawTimestamp = image.getTimestamp();
    confidenceTimestamp = confidenceImage.getTimestamp();
  }

  private static float[] world(Pose pose, float[] camera) {
    float[] points = new float[camera.length];
    for (int i = 0; i < points.length; i += 3) {
      pose.transformPoint(camera, i, points, i);
      if (!Float.isFinite(points[i]) || !Float.isFinite(points[i+1]) || !Float.isFinite(points[i+2])) {
        throw new IllegalArgumentException("Non-finite pose");
      }
    }
    return points;
  }

  void attachMetadata(JSONObject metadata) throws JSONException {
    metadata.put("schema_version", 2);
    metadata.put("raw_point_count", rawWorld.length / 3);
    metadata.put("filtered_point_count", filteredWorld.length / 3);
    metadata.put("raw_confidence_threshold", CONFIDENCE_THRESHOLD);
    metadata.put("raw_timestamp_ns", Long.toString(rawTimestamp));
    metadata.put("confidence_timestamp_ns", Long.toString(confidenceTimestamp));
    metadata.put("raw_confidence_timestamps_match", rawTimestamp == confidenceTimestamp);
    metadata.put("raw_confidence_pairing", "same_arcore_frame");
    metadata.put("raw_timestamp_matches_frame", Long.toString(rawTimestamp).equals(metadata.getString("frame_timestamp_ns")));
    metadata.put("confidence_binary", "uint8_0_to_255_row_major_no_padding");
  }

  String summary() {
    return "Raw " + rawWorld.length / 3 + "점 · 신뢰도 필터 " + filteredWorld.length / 3 + "점";
  }

  void write(File directory) throws IOException {
    SnapshotFiles.writeCloud(new File(directory, "raw_cloud.ply"), rawWorld, raw.cameraPoints);
    SnapshotFiles.writeCloud(new File(directory, "filtered_cloud.ply"), filteredWorld, filtered.cameraPoints);
    SnapshotFiles.writeDepth(new File(directory, "raw_depth_mm.bin"), raw.depthMillimeters);
    try (FileOutputStream out = new FileOutputStream(new File(directory, "confidence.bin"))) {
      out.write(confidence);
    }
  }
}
