package com.google.ar.core.examples.java.helloar;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

/** Depth pixels to physical camera coordinates: right +X, up +Y, forward -Z, meters. */
final class DepthPointProjector {
  static ByteBuffer filterConfidence(short[] depth, byte[] confidence, int threshold) {
    if (depth.length != confidence.length || threshold < 0 || threshold > 255) {
      throw new IllegalArgumentException("Invalid confidence layout or threshold");
    }
    ByteBuffer filtered = ByteBuffer.allocate(depth.length * 2).order(ByteOrder.LITTLE_ENDIAN);
    for (int i = 0; i < depth.length; i++) {
      filtered.putShort((confidence[i] & 0xff) >= threshold ? depth[i] : (short) 0);
    }
    filtered.flip();
    return filtered;
  }

  static final class Result {
    final float[] cameraPoints;
    final short[] depthMillimeters;

    Result(float[] cameraPoints, short[] depthMillimeters) {
      this.cameraPoints = cameraPoints;
      this.depthMillimeters = depthMillimeters;
    }
  }

  static Result project(ByteBuffer input, int width, int height, int rowStride, int pixelStride,
      float fx, float fy, float cx, float cy, int minMm, int maxMm) {
    if (width <= 0 || height <= 0 || pixelStride < 2 || rowStride < (width - 1) * pixelStride + 2
        || !Float.isFinite(fx) || !Float.isFinite(fy) || fx <= 0 || fy <= 0
        || !Float.isFinite(cx) || !Float.isFinite(cy) || minMm <= 0 || maxMm < minMm) {
      throw new IllegalArgumentException("Invalid depth layout, intrinsics, or range");
    }
    ByteBuffer pixels = input.duplicate().order(ByteOrder.LITTLE_ENDIAN);
    int base = pixels.position();
    long required = (long) base + (long) (height - 1) * rowStride + (long) (width - 1) * pixelStride + 2;
    if (required > pixels.limit()) {
      throw new IllegalArgumentException("Depth buffer is shorter than its declared layout");
    }
    short[] packed = new short[width * height];
    float[] points = new float[width * height * 3];
    int count = 0;
    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        int mm = pixels.getShort(base + y * rowStride + x * pixelStride) & 0xffff;
        packed[y * width + x] = (short) mm;
        if (mm < minMm || mm > maxMm) {
          continue;
        }
        float z = mm / 1000f;
        points[count++] = (x - cx) * z / fx;
        points[count++] = -(y - cy) * z / fy;
        points[count++] = -z;
      }
    }
    return new Result(Arrays.copyOf(points, count), packed);
  }
}
