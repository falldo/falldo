package com.google.ar.core.examples.java.helloar;

import android.app.Activity;
import android.media.Image;
import android.os.SystemClock;
import android.util.Log;
import android.widget.Button;
import android.widget.TextView;
import com.google.ar.core.Camera;
import com.google.ar.core.CameraIntrinsics;
import com.google.ar.core.Config;
import com.google.ar.core.Frame;
import com.google.ar.core.Pose;
import com.google.ar.core.Session;
import com.google.ar.core.TrackingState;
import com.google.ar.core.exceptions.NotTrackingException;
import com.google.ar.core.exceptions.NotYetAvailableException;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.TimeZone;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/** One depth frame only. Copies native resources on the render thread, writes on a worker. */
final class DepthSnapshotCapture {
  private static final int MIN_MM = 200;
  private static final int MAX_MM = 5000;
  private final Activity activity;
  private final Button button;
  private final TextView status;
  private final ExecutorService writer = Executors.newSingleThreadExecutor();
  private final AtomicBoolean busy = new AtomicBoolean();
  private volatile boolean requested;
  private long deadlineMs;
  private volatile boolean closed;
  private String waitReason = "추적 대기";
  private String loggedWaitReason = "";

  DepthSnapshotCapture(Activity activity, Button button, TextView status) {
    this.activity = activity;
    this.button = button;
    this.status = status;
    button.setOnClickListener(view -> request());
  }

  void request() {
    if (closed || !busy.compareAndSet(false, true)) {
      return;
    }
    button.setEnabled(false);
    status.setText("추적·깊이 대기… 같은 장면을 잠시 유지해 주세요");
    deadlineMs = SystemClock.elapsedRealtime() + 8000;
    waitReason = "추적 대기";
    loggedWaitReason = "";
    requested = true;
  }

  void cancelPending() {
    if (requested) {
      requested = false;
      finish("촬영이 중단됐어요. 앱으로 돌아와 다시 눌러 주세요.");
    }
  }

  void close() {
    closed = true;
    requested = false;
    writer.shutdown();
  }

  // Called before the next session.update(), while frame and camera are still current.
  void onFrame(Session session, Frame frame, Camera camera) {
    if (!requested || closed) {
      return;
    }
    if (SystemClock.elapsedRealtime() > deadlineMs) {
      requested = false;
      Log.w("DepthSnapshot", "Capture timeout: " + waitReason);
      finish("비교 캡처 대기 시간 초과: " + waitReason + "\n같은 영역을 천천히 옆으로 비춘 뒤 다시 눌러 주세요.");
      return;
    }
    if (session.getConfig().getDepthMode() == Config.DepthMode.DISABLED) {
      requested = false;
      finish("깊이가 꺼져 있어요. 일반 모드로 앱을 다시 실행해 주세요.");
      return;
    }
    if (camera.getTrackingState() != TrackingState.TRACKING) {
      waiting("추적 대기 · " + camera.getTrackingFailureReason());
      return;
    }
    try (Image image = acquire(frame, 0);
        Image rawImage = acquire(frame, 1);
        Image confidenceImage = acquire(frame, 2);
        Image cameraImage = acquire(frame, 3)) {
      // These APIs pair images by the current Frame, not equal image timestamps.
      // Raw preserves the last measurement timestamp even when reprojected to this camera pose.
      // Depth matches GPU texture geometry; CPU images can have a different crop/aspect ratio.
      CameraIntrinsics intrinsics = camera.getTextureIntrinsics();
      float[] focal = intrinsics.getFocalLength();
      float[] principal = intrinsics.getPrincipalPoint();
      int[] dimensions = intrinsics.getImageDimensions();
      // Same unrotated image coordinate convention as Google's Raw Depth codelab.
      float sx = (float) image.getWidth() / dimensions[0];
      float sy = (float) image.getHeight() / dimensions[1];
      float fx = focal[0] * sx;
      float fy = focal[1] * sy;
      float cx = principal[0] * sx;
      float cy = principal[1] * sy;
      Image.Plane plane = image.getPlanes()[0];
      DepthPointProjector.Result projected = DepthPointProjector.project(plane.getBuffer(),
          image.getWidth(), image.getHeight(), plane.getRowStride(), plane.getPixelStride(),
          fx, fy, cx, cy, MIN_MM, MAX_MM);
      if (projected.cameraPoints.length == 0) {
        waiting("일반 깊이의 0.2~5m 유효 점 없음");
        return;
      }
      Pose pose = camera.getPose();
      float[] worldPoints = new float[projected.cameraPoints.length];
      for (int i = 0; i < worldPoints.length; i += 3) {
        pose.transformPoint(projected.cameraPoints, i, worldPoints, i);
        if (!Float.isFinite(worldPoints[i]) || !Float.isFinite(worldPoints[i + 1])
            || !Float.isFinite(worldPoints[i + 2])) {
          throw new IllegalArgumentException("Non-finite camera pose");
        }
      }
      JSONObject metadata = new JSONObject();
      metadata.put("schema_version", 1);
      metadata.put("kind", "single_depth_frame");
      metadata.put("depth_source", "arcore_automatic_smoothed");
      metadata.put("units", "meters");
      metadata.put("coordinate_system", "arcore_world_opengl_y_up");
      metadata.put("projection_intrinsics", "camera_texture");
      metadata.put("frame_timestamp_ns", Long.toString(frame.getTimestamp()));
      metadata.put("depth_timestamp_ns", Long.toString(image.getTimestamp()));
      metadata.put("depth_width", image.getWidth());
      metadata.put("depth_height", image.getHeight());
      metadata.put("depth_intrinsics_fx_fy_cx_cy", floats(new float[] {fx, fy, cx, cy}));
      metadata.put("texture_intrinsics_fx_fy_cx_cy",
          floats(new float[] {focal[0], focal[1], principal[0], principal[1]}));
      metadata.put("texture_width", dimensions[0]);
      metadata.put("texture_height", dimensions[1]);
      metadata.put("camera_translation_m", floats(pose.getTranslation()));
      metadata.put("camera_rotation_xyzw", floats(pose.getRotationQuaternion()));
      metadata.put("min_depth_mm", MIN_MM);
      metadata.put("max_depth_mm", MAX_MM);
      metadata.put("point_count", worldPoints.length / 3);
      metadata.put("depth_binary", "uint16_little_endian_mm_row_major_no_padding");
      metadata.put("color", "synthetic_depth_gradient_not_camera_rgb");
      RawDepthComparison comparison = new RawDepthComparison(rawImage, confidenceImage, pose,
          image.getWidth(), image.getHeight(), fx, fy, cx, cy, MIN_MM, MAX_MM);
      comparison.attachMetadata(metadata);
      waitReason = "원본 사진·깊이 좌표 대응 준비";
      RgbSnapshot rgb = new RgbSnapshot(frame, cameraImage, image.getWidth(), image.getHeight());
      rgb.attachMetadata(metadata);
      requested = false;
      activity.runOnUiThread(() -> status.setText("점군 파일 저장 중…"));
      writer.execute(() -> save(worldPoints, projected, metadata, comparison, rgb));
    } catch (NotYetAvailableException | NotTrackingException e) {
      // Retry on following frames, up to the request deadline. Never reuse an old successful capture.
      waiting(waitReason);
    } catch (RuntimeException | JSONException e) {
      requested = false;
      Log.e("DepthSnapshot", "Capture failed", e);
      finish("캡처 실패: " + e.getClass().getSimpleName() + ". 다시 시도해 주세요.");
    }
  }

  private Image acquire(Frame frame, int kind) throws NotYetAvailableException, NotTrackingException {
    waitReason = kind == 0 ? "일반 깊이 수신 대기" : kind == 1 ? "Raw 깊이 수신 대기"
        : kind == 2 ? "Raw 신뢰도 수신 대기" : "원본 카메라 영상 수신 대기";
    if (kind == 0) return frame.acquireDepthImage16Bits();
    if (kind == 1) return frame.acquireRawDepthImage16Bits();
    if (kind == 2) return frame.acquireRawDepthConfidenceImage();
    return frame.acquireCameraImage();
  }

  private void waiting(String reason) {
    waitReason = reason;
    if (!reason.equals(loggedWaitReason)) {
      loggedWaitReason = reason;
      Log.i("DepthSnapshot", "Waiting: " + reason);
      activity.runOnUiThread(() -> { if (!closed) status.setText("비교 캡처 준비 중 · " + reason); });
    }
  }

  private static JSONArray floats(float[] values) throws JSONException {
    JSONArray result = new JSONArray();
    for (float value : values) {
      result.put(value);
    }
    return result;
  }

  private void save(float[] world, DepthPointProjector.Result projected, JSONObject metadata,
      RawDepthComparison comparison, RgbSnapshot rgb) {
    SimpleDateFormat format = new SimpleDateFormat("yyyyMMdd'T'HHmmss_SSS'Z'", Locale.US);
    format.setTimeZone(TimeZone.getTimeZone("UTC"));
    String id = format.format(new Date()) + "_" + UUID.randomUUID().toString().substring(0, 8);
    File directory = new File(activity.getFilesDir(), "captures/" + id);
    try {
      if (!directory.mkdirs()) {
        throw new IOException("Cannot create capture directory");
      }
      try (BufferedWriter out = new BufferedWriter(new OutputStreamWriter(
          new FileOutputStream(new File(directory, "cloud.ply")), StandardCharsets.UTF_8))) {
        out.write("ply\nformat ascii 1.0\ncomment single_frame units=m coordinates=ARCore_world_Y_up\n");
        out.write("element vertex " + world.length / 3 + "\nproperty float x\nproperty float y\nproperty float z\n");
        out.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n");
        for (int i = 0; i < world.length; i += 3) {
          float t = Math.max(0, Math.min(1, (-projected.cameraPoints[i + 2] - 0.2f) / 4.8f));
          int red = Math.round(255 * (1 - t));
          int green = Math.round(80 + 150 * (1 - Math.abs(2 * t - 1)));
          int blue = Math.round(255 * t);
          out.write(Float.toString(world[i]) + " " + Float.toString(world[i + 1]) + " "
              + Float.toString(world[i + 2]) + " " + red + " " + green + " " + blue + "\n");
        }
      }
      ByteBuffer packed = ByteBuffer.allocate(projected.depthMillimeters.length * 2).order(ByteOrder.LITTLE_ENDIAN);
      for (short value : projected.depthMillimeters) {
        packed.putShort(value);
      }
      try (FileOutputStream out = new FileOutputStream(new File(directory, "depth_mm.bin"))) {
        out.write(packed.array());
      }
      comparison.write(directory);
      rgb.write(directory);
      metadata.put("capture_id", id);
      // Written last: PC tools treat this as the completion marker.
      try (FileOutputStream out = new FileOutputStream(new File(directory, "metadata.json"))) {
        out.write(metadata.toString(2).getBytes(StandardCharsets.UTF_8));
      }
      Log.i("DepthSnapshot", "Saved capture=" + id + ", points=" + world.length / 3);
      finish("저장 완료 · 일반 " + world.length / 3 + "점\n" + comparison.summary()
          + "\n원본 사진 포함 · PC에서 사진과 점군을 비교하세요.");
    } catch (IOException | JSONException e) {
      Log.e("DepthSnapshot", "Save failed", e);
      finish("저장 실패: " + e.getClass().getSimpleName() + ". 저장 공간을 확인해 주세요.");
    }
  }

  private void finish(String text) {
    busy.set(false);
    activity.runOnUiThread(() -> {
      if (!closed) {
        button.setEnabled(true);
        status.setText(text);
      }
    });
  }
}
