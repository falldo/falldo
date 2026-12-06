package com.google.ar.core.examples.java.helloar;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;

final class SnapshotFiles {
  static void writeCloud(File file, float[] world, float[] cameraPoints) throws IOException {
    try (BufferedWriter out = new BufferedWriter(new OutputStreamWriter(
        new FileOutputStream(file), StandardCharsets.UTF_8))) {
      out.write("ply\nformat ascii 1.0\ncomment single_frame units=m coordinates=ARCore_world_Y_up\n");
      out.write("element vertex " + world.length / 3 + "\nproperty float x\nproperty float y\nproperty float z\n");
      out.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n");
      for (int i = 0; i < world.length; i += 3) {
        float t = Math.max(0, Math.min(1, (-cameraPoints[i + 2] - 0.2f) / 4.8f));
        int red = Math.round(255 * (1 - t));
        int green = Math.round(80 + 150 * (1 - Math.abs(2 * t - 1)));
        int blue = Math.round(255 * t);
        out.write(Float.toString(world[i]) + " " + Float.toString(world[i + 1]) + " "
            + Float.toString(world[i + 2]) + " " + red + " " + green + " " + blue + "\n");
      }
    }
  }

  static void writeDepth(File file, short[] depth) throws IOException {
    ByteBuffer bytes = ByteBuffer.allocate(depth.length * 2).order(ByteOrder.LITTLE_ENDIAN);
    for (short value : depth) bytes.putShort(value);
    try (FileOutputStream out = new FileOutputStream(file)) {
      out.write(bytes.array());
    }
  }
}
