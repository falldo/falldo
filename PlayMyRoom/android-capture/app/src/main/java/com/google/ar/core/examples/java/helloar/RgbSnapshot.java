package com.google.ar.core.examples.java.helloar;

import android.graphics.Bitmap;
import android.media.Image;
import com.google.ar.core.CameraIntrinsics;
import com.google.ar.core.Coordinates2d;
import com.google.ar.core.Frame;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/** CPU camera image and the depth-aligned reference crop copied from one ARCore Frame. */
final class RgbSnapshot {
  private final int width, height, refWidth, refHeight;
  private final int[] cameraPixels, referencePixels;
  private final byte[] depthRgb;
  private final float[] depthToImage, textureToView;
  private final long timestamp, androidTimestamp;
  private final float[] imageFocal, imagePrincipal;

  RgbSnapshot(Frame frame, Image image, int depthWidth, int depthHeight) {
    width = image.getWidth(); height = image.getHeight();
    timestamp = image.getTimestamp(); androidTimestamp = frame.getAndroidCameraTimestamp();
    CameraIntrinsics intrinsics = frame.getCamera().getImageIntrinsics();
    imageFocal = intrinsics.getFocalLength(); imagePrincipal = intrinsics.getPrincipalPoint();
    ByteBuffer[] planes = new ByteBuffer[3];
    int[] rows = new int[3], strides = new int[3];
    for (int i = 0; i < 3; i++) {
      planes[i] = image.getPlanes()[i].getBuffer().duplicate();
      rows[i] = image.getPlanes()[i].getRowStride();
      strides[i] = image.getPlanes()[i].getPixelStride();
    }
    cameraPixels = YuvPixels.argb(width, height, planes, rows, strides);
    // ARCore's documented depth TEXTURE_NORMALIZED -> CPU IMAGE_PIXELS conversion.
    depthToImage = affine(frame, Coordinates2d.IMAGE_PIXELS);
    textureToView = affine(frame, Coordinates2d.VIEW_NORMALIZED);
    refWidth = Math.min(960, width);
    refHeight = Math.max(1, Math.round((float) refWidth * depthHeight / depthWidth));
    referencePixels = new int[refWidth * refHeight];
    for (int y = 0; y < refHeight; y++) for (int x = 0; x < refWidth; x++) {
      referencePixels[y * refWidth + x] = YuvPixels.sample(cameraPixels, width, height,
          depthToImage, (x + 0.5f) / refWidth, (y + 0.5f) / refHeight);
    }
    depthRgb = new byte[depthWidth * depthHeight * 3];
    for (int y = 0; y < depthHeight; y++) for (int x = 0; x < depthWidth; x++) {
      int color = YuvPixels.sample(cameraPixels, width, height, depthToImage,
          (float) x / depthWidth, (float) y / depthHeight);
      int index = (y * depthWidth + x) * 3;
      depthRgb[index] = (byte) (color >> 16);
      depthRgb[index+1] = (byte) (color >> 8);
      depthRgb[index+2] = (byte) color;
    }
  }

  private static float[] affine(Frame frame, Coordinates2d destination) {
    float[] output = new float[6];
    frame.transformCoordinates2d(Coordinates2d.TEXTURE_NORMALIZED,
        new float[] {0, 0, 1, 0, 0, 1}, destination, output);
    return new float[] {output[2]-output[0], output[4]-output[0], output[0],
        output[3]-output[1], output[5]-output[1], output[1]};
  }

  void attachMetadata(JSONObject metadata) throws JSONException {
    metadata.put("schema_version", 3);
    metadata.put("rgb_pairing", "same_arcore_frame");
    metadata.put("rgb_timestamp_ns", Long.toString(timestamp));
    metadata.put("android_camera_timestamp_ns", Long.toString(androidTimestamp));
    metadata.put("rgb_width", width); metadata.put("rgb_height", height);
    metadata.put("reference_rgb_width", refWidth); metadata.put("reference_rgb_height", refHeight);
    metadata.put("depth_to_image_affine", json(depthToImage));
    metadata.put("texture_to_view_affine", json(textureToView));
    metadata.put("image_intrinsics_fx_fy_cx_cy", json(new float[] {
        imageFocal[0], imageFocal[1], imagePrincipal[0], imagePrincipal[1]}));
    metadata.put("rgb_conversion", "yuv420_bt601_limited_approximate");
    metadata.put("depth_rgb_binary", "uint8_RGB_row_major_depth_grid");
  }

  private static JSONArray json(float[] values) throws JSONException {
    JSONArray array = new JSONArray();
    for (float value : values) array.put(value);
    return array;
  }

  void write(File directory) throws IOException {
    png(new File(directory, "camera_rgb.png"), cameraPixels, width, height);
    png(new File(directory, "reference_rgb.png"), referencePixels, refWidth, refHeight);
    try (FileOutputStream out = new FileOutputStream(new File(directory, "depth_rgb.bin"))) {
      out.write(depthRgb);
    }
  }

  byte[] alignedRgb() { return depthRgb; }

  byte[] referenceJpeg() throws IOException {
    Bitmap bitmap = Bitmap.createBitmap(referencePixels, refWidth, refHeight, Bitmap.Config.ARGB_8888);
    try (ByteArrayOutputStream out = new ByteArrayOutputStream()) {
      if (!bitmap.compress(Bitmap.CompressFormat.JPEG, 85, out)) throw new IOException("JPEG encoding failed");
      return out.toByteArray();
    } finally { bitmap.recycle(); }
  }

  private static void png(File file, int[] pixels, int width, int height) throws IOException {
    Bitmap bitmap = Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888);
    try (FileOutputStream out = new FileOutputStream(file)) {
      if (!bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)) throw new IOException("PNG encoding failed");
    } finally { bitmap.recycle(); }
  }
}
