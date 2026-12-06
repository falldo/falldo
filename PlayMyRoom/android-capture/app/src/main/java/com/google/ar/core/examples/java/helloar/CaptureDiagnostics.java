package com.google.ar.core.examples.java.helloar;

import android.app.Activity;
import android.media.Image;
import android.os.SystemClock;
import android.util.Log;
import android.widget.TextView;
import com.google.ar.core.Camera;
import com.google.ar.core.Frame;
import com.google.ar.core.Plane;
import com.google.ar.core.PointCloud;
import com.google.ar.core.Pose;
import com.google.ar.core.Session;
import com.google.ar.core.TrackingState;
import com.google.ar.core.exceptions.NotTrackingException;
import com.google.ar.core.exceptions.NotYetAvailableException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;

/** Project extension: inspect capture inputs before attempting room reconstruction. */
final class CaptureDiagnostics {
  private static final String TAG = "CaptureDiagnostics";
  private final Activity activity;
  private final TextView textView;
  private volatile boolean depthEnabled;
  private volatile boolean depthSupported;
  private volatile boolean sensorAssistActive;
  private long lastSampleMs;
  private long lastLogMs;
  private int depthSamples;
  private final boolean[] recentTracking = new boolean[40];
  private int sampleCount;
  private int sampleIndex;

  CaptureDiagnostics(Activity activity, TextView textView) {
    this.activity = activity;
    this.textView = textView;
  }

  void setDepthState(boolean supported, boolean enabled) {
    depthSupported = supported;
    depthEnabled = enabled;
  }

  void setSensorAssistActive(boolean active) {
    sensorAssistActive = active;
  }

  // Called only on the render thread. Android views are updated on the main thread.
  void update(Session session, Frame frame, Camera camera) {
    long now = SystemClock.elapsedRealtime();
    if (now - lastSampleMs < 250) {
      return;
    }
    lastSampleMs = now;
    boolean tracking = camera.getTrackingState() == TrackingState.TRACKING;
    recentTracking[sampleIndex] = tracking;
    sampleIndex = (sampleIndex + 1) % recentTracking.length;
    sampleCount = Math.min(sampleCount + 1, recentTracking.length);
    int trackedSamples = 0;
    for (int i = 0; i < sampleCount; i++) {
      if (recentTracking[i]) {
        trackedSamples++;
      }
    }
    int planes = 0;
    for (Plane plane : session.getAllTrackables(Plane.class)) {
      if (plane.getTrackingState() == TrackingState.TRACKING && plane.getSubsumedBy() == null) {
        planes++;
      }
    }

    String poseText = "위치·방향: 유효하지 않음 (추적 대기)";
    String pointsText = "특징점: — (추적 대기)";
    if (tracking) {
      Pose pose = camera.getPose();
      poseText = String.format(Locale.US,
          "위치(m): X %.2f  Y %.2f  Z %.2f\n방향(q): %.2f, %.2f, %.2f, %.2f",
          pose.tx(), pose.ty(), pose.tz(), pose.qx(), pose.qy(), pose.qz(), pose.qw());
      try (PointCloud points = frame.acquirePointCloud()) {
        pointsText = "특징점: " + points.getPoints().remaining() / 4 + "개 (현재 점군)";
      } catch (RuntimeException e) {
        pointsText = "특징점: 오류 " + e.getClass().getSimpleName();
      }
    }

    String depthStatus;
    String depthText;
    String depthMetrics = "";
    if (!depthEnabled) {
      depthStatus = "DISABLED";
      depthText = depthSupported ? "깊이: DISABLED (추적만 비교 중)" : "깊이: DISABLED (자동 깊이 미지원)";
    } else if (!tracking) {
      depthStatus = "WAIT_TRACKING";
      depthText = "깊이: WAIT_TRACKING (현재 값 없음)";
    } else {
      try (Image depth = frame.acquireDepthImage16Bits()) {
        Image.Plane plane = depth.getPlanes()[0];
        ByteBuffer pixels = plane.getBuffer().duplicate().order(ByteOrder.LITTLE_ENDIAN);
        int base = pixels.position();
        int valid = 0;
        int minimum = Integer.MAX_VALUE;
        int maximum = 0;
        for (int y = 0; y < depth.getHeight(); y++) {
          for (int x = 0; x < depth.getWidth(); x++) {
            int millimeters = pixels.getShort(
                base + y * plane.getRowStride() + x * plane.getPixelStride()) & 0xffff;
            if (millimeters > 0) {
              valid++;
              minimum = Math.min(minimum, millimeters);
              maximum = Math.max(maximum, millimeters);
            }
          }
        }
        int center = pixels.getShort(base + (depth.getHeight() / 2) * plane.getRowStride()
            + (depth.getWidth() / 2) * plane.getPixelStride()) & 0xffff;
        depthSamples++;
        double depthAgeSeconds=(frame.getTimestamp()-depth.getTimestamp())/1e9;
        depthStatus = depthAgeSeconds>2 ? "STALLED" : valid > 0 ? "READY" : "NO_VALID_PIXELS";
        String centerText = center == 0 ? "미측정" : String.format(Locale.US, "%.2f m", center / 1000f);
        String rangeText = valid == 0 ? "미측정"
            : String.format(Locale.US, "%.2f–%.2f m", minimum / 1000f, maximum / 1000f);
        double validPercent = 100.0 * valid / ((long) depth.getWidth() * depth.getHeight());
        depthText = String.format(Locale.US,
            "깊이: %s %d×%d | 조회 %d회\n깊이 영상 지연: %.2f초\n유효(>0): %.1f%% (정확도 아님)\nZ 범위: %s\n깊이영상 중앙 Z: %s",
            depthStatus, depth.getWidth(), depth.getHeight(), depthSamples,
            depthAgeSeconds, validPercent, rangeText, centerText);
        depthMetrics = String.format(Locale.US, ", centerMm=%d, validPercent=%.1f, depthAgeSeconds=%.3f", center, validPercent,depthAgeSeconds);
      } catch (NotYetAvailableException e) {
        depthStatus = "NOT_YET_AVAILABLE";
        depthText = "깊이: NOT_YET_AVAILABLE (추정 대기)";
      } catch (NotTrackingException e) {
        depthStatus = "WAIT_TRACKING";
        depthText = "깊이: WAIT_TRACKING (현재 값 없음)";
      } catch (RuntimeException e) {
        depthStatus = "ERROR:" + e.getClass().getSimpleName();
        depthText = "깊이: " + depthStatus;
      }
    }

    String status = "추적: " + camera.getTrackingState()
        + " | 사유: " + camera.getTrackingFailureReason();
    String text = "수집 데이터 확인 · 0.25초 간격\n" + status + "\n" + poseText
        + String.format(Locale.US, "\n추적 표본: %d/%d (최근 최대 40개)", trackedSamples, sampleCount)
        + "\n평면: " + planes + "개 | " + pointsText + "\n"
        + depthText + "\n자동 깊이: " + (depthEnabled ? "지원·켜짐" : depthSupported ? "지원·진단용 꺼짐" : "미지원")
        + " · 깊이는 추정값"
        + "\n센서 수신 보조: " + (sensorAssistActive ? "켜짐" : "꺼짐·미등록");
    activity.runOnUiThread(() -> textView.setText(text));
    if (now - lastLogMs >= 1000) {
      // Do not write camera images or pose coordinates to logcat.
      Log.i(TAG, "AR status: tracking=" + camera.getTrackingState()
          + ", reason=" + camera.getTrackingFailureReason() + ", planes=" + planes
          + ", " + pointsText + ", depth=" + depthStatus + ", depthSamples=" + depthSamples
          + depthMetrics);
      lastLogMs = now;
    }
  }
}
