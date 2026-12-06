package com.google.ar.core.examples.java.helloar;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** Known geometry checks: units, handedness, unsigned depth, stride, range and truncation. */
public final class DepthPointProjectorCheck {
  private static void near(float actual, float expected) {
    if (Math.abs(actual - expected) > 0.00001f) {
      throw new AssertionError("Expected " + expected + ", got " + actual);
    }
  }

  public static void main(String[] args) {
    ByteBuffer plane = ByteBuffer.allocate(18).order(ByteOrder.LITTLE_ENDIAN);
    for (int i = 0; i < 9; i++) plane.putShort((short) 1000);
    plane.flip();
    float[] xyz = DepthPointProjector.project(plane, 3, 3, 6, 2, 2, 2, 1, 1, 200, 5000).cameraPoints;
    near(xyz[0], -0.5f); near(xyz[1], 0.5f); near(xyz[2], -1);
    near(xyz[12], 0); near(xyz[13], 0); near(xyz[14], -1);
    near(xyz[24], 0.5f); near(xyz[25], -0.5f); near(xyz[26], -1);

    ByteBuffer padded = ByteBuffer.allocate(25).order(ByteOrder.LITTLE_ENDIAN);
    padded.position(3);
    padded.putShort(3, (short) 1000); padded.putShort(7, (short) 0);
    padded.putShort(13, (short) 2000); padded.putShort(17, (short) 65000);
    DepthPointProjector.Result result = DepthPointProjector.project(padded, 2, 2, 10, 4, 2, 2, 0, 0, 200, 5000);
    if (result.cameraPoints.length != 6 || result.depthMillimeters.length != 4) throw new AssertionError();
    near(result.cameraPoints[3], 0); near(result.cameraPoints[4], -1); near(result.cameraPoints[5], -2);
    if ((result.depthMillimeters[3] & 0xffff) != 65000) throw new AssertionError("Unsigned depth lost");
    float[] unsigned = DepthPointProjector.project(padded, 2, 2, 10, 4, 2, 2, 0, 0, 1, 65535).cameraPoints;
    near(unsigned[8], -65);
    try {
      DepthPointProjector.project(ByteBuffer.allocate(2), 3, 3, 6, 2, 2, 2, 1, 1, 200, 5000);
      throw new AssertionError("Truncated depth accepted");
    } catch (IllegalArgumentException expected) { }
    ByteBuffer masked = DepthPointProjector.filterConfidence(
        new short[] {1000, 2000, 3000, (short) 65000}, new byte[] {0, 127, (byte) 128, (byte) 255}, 128);
    if ((masked.getShort(0) & 0xffff) != 0 || (masked.getShort(2) & 0xffff) != 0
        || (masked.getShort(4) & 0xffff) != 3000 || (masked.getShort(6) & 0xffff) != 65000) {
      throw new AssertionError("Confidence boundary or unsigned value error");
    }
    System.out.println("PASS: plane, axes, units, strides, unsigned values, range, truncation, confidence boundaries");
  }
}
