package com.google.ar.core.examples.java.helloar;

import java.nio.ByteBuffer;

/** Stride-aware YUV_420_888 conversion. Approximate BT.601 limited-range display colours. */
final class YuvPixels {
  static int[] argb(int width, int height, ByteBuffer[] planes, int[] rows, int[] strides) {
    int[] pixels = new int[width * height];
    int[] base = {planes[0].position(), planes[1].position(), planes[2].position()};
    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        int yy = planes[0].get(base[0] + y * rows[0] + x * strides[0]) & 255;
        int u = (planes[1].get(base[1] + (y / 2) * rows[1] + (x / 2) * strides[1]) & 255) - 128;
        int v = (planes[2].get(base[2] + (y / 2) * rows[2] + (x / 2) * strides[2]) & 255) - 128;
        int c = Math.max(0, yy - 16);
        int r = clamp((298 * c + 409 * v + 128) >> 8);
        int g = clamp((298 * c - 100 * u - 208 * v + 128) >> 8);
        int b = clamp((298 * c + 516 * u + 128) >> 8);
        pixels[y * width + x] = 0xff000000 | r << 16 | g << 8 | b;
      }
    }
    return pixels;
  }

  static int sample(int[] pixels, int width, int height, float[] affine, float s, float t) {
    float x = affine[0] * s + affine[1] * t + affine[2];
    float y = affine[3] * s + affine[4] * t + affine[5];
    if (!Float.isFinite(x) || !Float.isFinite(y) || x < -0.01f || y < -0.01f || x > width || y > height) {
      throw new IllegalArgumentException("Depth-to-camera coordinate outside CPU image");
    }
    return pixels[Math.min(height-1, Math.max(0, (int) y)) * width
        + Math.min(width-1, Math.max(0, (int) x))];
  }

  private static int clamp(int value) { return Math.max(0, Math.min(255, value)); }
}
