package com.google.ar.core.examples.java.helloar;

import android.content.Context;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.util.Log;
import java.util.Locale;

/** Sensor delivery workaround and diagnostics; does not estimate or override ARCore poses. */
final class SensorRateProbe implements SensorEventListener {
  private final SensorManager manager;
  private final long[] firstNs = new long[2];
  private final long[] lastLogNs = new long[2];
  private final int[] counts = new int[2];

  SensorRateProbe(Context context) {
    manager = (SensorManager) context.getSystemService(Context.SENSOR_SERVICE);
  }

  boolean start() {
    stop();
    boolean allRegistered = true;
    int[] types = {Sensor.TYPE_ACCELEROMETER_UNCALIBRATED, Sensor.TYPE_GYROSCOPE_UNCALIBRATED};
    for (int i = 0; i < types.length; i++) {
      firstNs[i] = lastLogNs[i] = 0;
      counts[i] = 0;
      Sensor sensor = manager.getDefaultSensor(types[i]);
      if (sensor == null) {
        Log.i("SensorRateProbe", "type=" + types[i] + ", unavailable");
        allRegistered = false;
        continue;
      }
      int periodUs = Math.max(10000, sensor.getMinDelay());
      boolean registered = manager.registerListener(this, sensor, periodUs, 0);
      allRegistered &= registered;
      Log.i("SensorRateProbe", "type=" + types[i] + ", registered=" + registered
          + ", requestedUs=" + periodUs + ", minDelayUs=" + sensor.getMinDelay());
    }
    return allRegistered;
  }

  void stop() {
    manager.unregisterListener(this);
  }

  @Override
  public void onSensorChanged(SensorEvent event) {
    int i = event.sensor.getType() == Sensor.TYPE_ACCELEROMETER_UNCALIBRATED ? 0 : 1;
    if (firstNs[i] == 0) {
      firstNs[i] = lastLogNs[i] = event.timestamp;
    }
    counts[i]++;
    if (event.timestamp - lastLogNs[i] >= 1_000_000_000L) {
      double hz = (counts[i] - 1) * 1e9 / (event.timestamp - firstNs[i]);
      Log.i("SensorRateProbe", String.format(Locale.US,
          "type=%d, events=%d, timestampHz=%.2f", event.sensor.getType(), counts[i], hz));
      lastLogNs[i] = event.timestamp;
    }
  }

  @Override
  public void onAccuracyChanged(Sensor sensor, int accuracy) {}
}
