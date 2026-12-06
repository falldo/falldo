package com.google.ar.core.examples.java.helloar;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.media.Image;
import android.os.Build;
import android.os.SystemClock;
import android.util.Log;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.TextView;
import com.google.ar.core.Camera;
import com.google.ar.core.CameraIntrinsics;
import com.google.ar.core.Config;
import com.google.ar.core.Frame;
import com.google.ar.core.Session;
import com.google.ar.core.TrackingState;
import com.google.ar.core.exceptions.NotYetAvailableException;
import com.google.ar.core.exceptions.NotTrackingException;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.net.HttpURLConnection;
import java.net.URI;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import org.json.JSONArray;
import org.json.JSONObject;

/** A bounded one-packet pipeline. ARCore Images never escape the render thread. */
final class LiveDepthStream {
  static final int PERMISSION_REQUEST = 1701;
  private static final String LOCAL_NETWORK = "android.permission.ACCESS_LOCAL_NETWORK";
  private static final long TRACKING_RECOVERY_MS = 8_000L;
  private final Activity activity;
  private final Button toggle;
  private final TextView status;
  private final SharedPreferences preferences;
  private final ExecutorService network = Executors.newSingleThreadExecutor();
  private final AtomicBoolean busy = new AtomicBoolean();
  private volatile String sessionId = "";
  private volatile boolean ready, closed;
  private boolean tracked;
  private volatile long trackingPauseSince = -1;
  private long nextFrame;
  private int sequence;
  private String address, token;
  private final int captureIntervalMs;
  private volatile DepthFrameGate depthGate = new DepthFrameGate();
  private final ScanReference scanReference = new ScanReference();

  LiveDepthStream(Activity activity, Button toggle, Button settings, TextView status) {
    this.activity = activity; this.toggle = toggle; this.status = status;
    preferences = activity.getSharedPreferences("live_scan", 0);
    // The faster profile is a controlled input-quality comparison, not a guaranteed 5 Hz.
    // Keep the previous 700 ms profile unless explicitly configured during USB pairing.
    if (activity.getIntent().hasExtra("live_interval_ms")) {
      int requested = activity.getIntent().getIntExtra("live_interval_ms", 700);
      preferences.edit().putInt("interval_ms", requested == 200 ? 200 : 700).apply();
    }
    captureIntervalMs = preferences.getInt("interval_ms", 700) == 200 ? 200 : 700;
    // Initial pairing can be supplied during USB installation; subsequent use needs no cable.
    String initialAddress = activity.getIntent().getStringExtra("live_url");
    String initialToken = activity.getIntent().getStringExtra("live_token");
    if (initialAddress != null && initialToken != null) {
      preferences.edit().putString("url", initialAddress).putString("token", initialToken).apply();
    }
    address = preferences.getString("url", ""); token = preferences.getString("token", "");
    toggle.setOnClickListener(v -> { if (sessionId.isEmpty()) start(); else stop("사용자가 스캔을 종료했어요"); });
    settings.setOnClickListener(v -> settings());
  }

  private void settings() {
    if (!sessionId.isEmpty()) { message("먼저 무선 스캔을 종료해 주세요"); return; }
    LinearLayout form = new LinearLayout(activity); form.setOrientation(LinearLayout.VERTICAL);
    int pad = Math.round(20*activity.getResources().getDisplayMetrics().density);
    form.setPadding(pad, pad/2, pad, 0);
    TextView description = new TextView(activity);
    description.setText("PC 무선 스캔 화면의 주소와 연결 코드를 입력해 주세요. 같은 Wi-Fi에 연결해야 해요.");
    form.addView(description);
    EditText host = new EditText(activity); host.setSingleLine(true); host.setHint("PC 주소 (http://192.168.x.x:8766)"); host.setText(address);
    host.setInputType(android.text.InputType.TYPE_CLASS_TEXT|android.text.InputType.TYPE_TEXT_VARIATION_URI);
    form.addView(host);
    EditText code = new EditText(activity); code.setSingleLine(true); code.setHint("연결 코드"); code.setText(token); form.addView(code);
    AlertDialog dialog = new AlertDialog.Builder(activity).setTitle("PC 무선 연결").setView(form)
        .setNegativeButton("취소", null).setPositiveButton("저장", null).create();
    dialog.setOnShowListener(d -> dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v -> {
      String url = host.getText().toString().trim(), key = code.getText().toString().trim();
      try {
        validateAddress(url);
        if (!key.matches("[a-f0-9]{16}")) throw new IllegalArgumentException("PC에 표시된 16자리 연결 코드를 입력해 주세요");
        address = url; token = key;
        preferences.edit().putString("url", address).putString("token", token).apply();
        message("연결 설정 저장 완료 · 무선 스캔 시작을 눌러 주세요"); dialog.dismiss();
      } catch (IllegalArgumentException e) { host.setError(e.getMessage()); }
    }));
    dialog.show();
  }

  private static void validateAddress(String value) {
    try {
      URI uri = URI.create(value);
      String host = uri.getHost();
      if (!"http".equals(uri.getScheme()) || host == null || uri.getRawUserInfo() != null
          || uri.getRawQuery() != null || uri.getRawFragment() != null
          || (uri.getPath() != null && !uri.getPath().isEmpty()) || uri.getPort() < 1024 || uri.getPort() > 65535)
        throw new IllegalArgumentException();
      String[] parts = host.split("\\.");
      if (parts.length != 4) throw new IllegalArgumentException();
      int[] octets = new int[4];
      for (int i = 0; i < 4; i++) {
        if (!parts[i].matches("0|[1-9][0-9]{0,2}")) throw new IllegalArgumentException();
        octets[i] = Integer.parseInt(parts[i]);
        if (octets[i] > 255) throw new IllegalArgumentException();
      }
      if (!(octets[0] == 10 || (octets[0] == 172 && octets[1] >= 16 && octets[1] <= 31)
          || (octets[0] == 192 && octets[1] == 168))) throw new IllegalArgumentException();
    } catch (RuntimeException e) {
      throw new IllegalArgumentException("PC 화면의 로컬 IPv4 주소를 입력해 주세요 (끝에 / 없이)");
    }
  }

  private void start() {
    if (closed) return;
    try { validateAddress(address); } catch (IllegalArgumentException e) { settings(); return; }
    if (!token.matches("[a-f0-9]{16}")) { settings(); return; }
    if (Build.VERSION.SDK_INT >= 37 && activity.checkSelfPermission(LOCAL_NETWORK) != PackageManager.PERMISSION_GRANTED) {
      message("PC 전송을 위해 로컬 네트워크 권한을 허용한 뒤 시작을 다시 눌러 주세요");
      activity.requestPermissions(new String[] {LOCAL_NETWORK}, PERMISSION_REQUEST); return;
    }
    final String id = UUID.randomUUID().toString().replace("-", "");
    final String target = address, code = token;
    sessionId = id; ready = false; tracked = false; nextFrame = 0; sequence = 0;
    trackingPauseSince = -1;
    depthGate = new DepthFrameGate();
    scanReference.begin(id);
    toggle.setText("무선 스캔 종료"); message("PC에 연결 중…");
    network.execute(() -> {
      try {
        post(target, code, "/v1/start", new JSONObject().put("session_id", id).toString().getBytes(StandardCharsets.UTF_8), false);
        if (sessionId.equals(id)) { ready = true; message("연결 완료 · TRACKING 후 천천히 이동해 주세요"); }
      } catch (Exception e) { fail(id, e); }
    });
  }

  void stop(String reason) {
    final String id = sessionId;
    if (id.isEmpty()) return;
    final String target = address, code = token;
    ready = false; sessionId = "";
    scanReference.clear();
    activity.runOnUiThread(() -> { if (!closed) { toggle.setText("무선 스캔 시작"); status.setText(reason+" · 다시 시작하면 새 지도로 기록해요"); } });
    network.execute(() -> {
      try { post(target, code, "/v1/end", new JSONObject().put("session_id", id).put("reason", reason).toString().getBytes(StandardCharsets.UTF_8), false); }
      catch (Exception e) { Log.w("LiveScan", "End notice failed: "+e.getClass().getSimpleName()); }
    });
  }

  void close() { stop("앱 종료"); closed = true; network.shutdown(); }

  private boolean canCapture(String id, Camera camera, long now) {
    TrackingState cameraState = camera.getTrackingState();
    TrackingState anchorState = scanReference.trackingState(id);
    if (!sessionId.equals(id)) return false;
    if (cameraState == TrackingState.STOPPED || anchorState == TrackingState.STOPPED) {
      stop("추적 종료 · 카메라 " + cameraState + " / 기준점 " + anchorState);
      return false;
    }
    if (cameraState == TrackingState.TRACKING && anchorState == TrackingState.TRACKING) {
      if (trackingPauseSince >= 0) {
        Log.i("LiveScan", "Tracking resumed after " + (now - trackingPauseSince) + " ms");
        trackingPauseSince = -1;
        message("추적 복구 · 같은 스캔을 이어가요");
      }
      return true;
    }
    if (!tracked) return false;
    String reason = "카메라 " + cameraState + " / 기준점 " + anchorState + " / " + camera.getTrackingFailureReason();
    if (trackingPauseSince < 0) {
      trackingPauseSince = now;
      Log.i("LiveScan", "Tracking paused: " + reason);
      message("추적 복구 대기 · 방금 보던 가구나 모서리를 천천히 비춰 주세요");
    } else if (now - trackingPauseSince >= TRACKING_RECOVERY_MS) {
      stop("추적 복구 시간 초과 · " + reason);
    }
    return false;
  }

  void onFrame(Session session, Frame frame, Camera camera) {
    if (!ready || closed) return;
    final String id = sessionId;
    long now = SystemClock.elapsedRealtime();
    if (id.isEmpty() || !canCapture(id,camera,now)) return;
    tracked = true;
    if (session.getConfig().getDepthMode() == Config.DepthMode.DISABLED) { stop("깊이가 꺼져 있어요"); return; }
    if (sequence >= 600) { stop("600장 수집 완료"); return; }
    if (now < nextFrame || !busy.compareAndSet(false, true)) return;
    nextFrame = now+captureIntervalMs;
    try (Image depth = frame.acquireDepthImage16Bits(); Image raw = frame.acquireRawDepthImage16Bits();
         Image confidence = frame.acquireRawDepthConfidenceImage(); Image image = frame.acquireCameraImage()) {
      int w = depth.getWidth(), h = depth.getHeight();
      if (raw.getWidth() != w || raw.getHeight() != h || confidence.getWidth() != w || confidence.getHeight() != h)
        throw new IllegalArgumentException("Depth sizes differ");
      // Full may be cached from an EARLIER pose on a compute-constrained device.
      // Raw is documented as reprojected into the CURRENT pose even with an old timestamp.
      // Do not silently drop every packet or attach stale Full geometry to a current pose.
      // Some devices offset Frame time from image time slightly. The CPU image acquired from
      // this Frame is also an authoritative current-image pairing, not an arbitrary tolerance.
      boolean currentFull = depth.getTimestamp() == frame.getTimestamp()
          || depth.getTimestamp() == image.getTimestamp();
      byte[] depths = currentFull ? copy(depth, 2) : new byte[w*h*2];
      byte[] raws = copy(raw, 2), confidences = copy(confidence, 1);
      int fullPixels=0, strongRawPixels=0;
      for (int i=0; i<w*h; i++) {
        int fullMm=(depths[i*2]&255)|((depths[i*2+1]&255)<<8);
        int rawMm=(raws[i*2]&255)|((raws[i*2+1]&255)<<8);
        if (fullMm>=200 && fullMm<=5000) fullPixels++;
        if (rawMm>=200 && rawMm<=5000 && (confidences[i]&255)>=128) strongRawPixels++;
      }
      DepthFrameGate.Result quality=depthGate.check(now,frame.getTimestamp(),image.getTimestamp(),
          depth.getTimestamp(),raw.getTimestamp(),fullPixels,strongRawPixels);
      Log.i("DepthQuality", "state="+quality.status+", fullPixels="+fullPixels+", strongRawPixels="+strongRawPixels
          +", rawNew="+quality.newRaw+", rawAgeMs="+(quality.rawAgeNs/1000000)+", fullAgeMs="+(quality.fullAgeNs/1000000));
      if (!quality.usable) {
        busy.set(false);
        String reason="깊이 갱신 대기 · 현재 Full "+fullPixels+"개 / 새 Raw "+(quality.newRaw ? strongRawPixels : 0)+"개";
        if (quality.stop) stop("깊이 갱신 중단 · 앱을 완전히 종료한 뒤 다시 열어 주세요");
        else message(reason+"\n현재 장면은 지도에 추가하지 않아요. 잠시 천천히 옆으로 이동해 주세요");
        return;
      }
      if (!sessionId.equals(id)) { busy.set(false);return; }
      ScanReference.Sample reference=scanReference.sample(id,session,camera);
      if (reference==null) {
        busy.set(false);
        return;
      }
      RgbSnapshot rgb = new RgbSnapshot(frame, image, w, h);
      CameraIntrinsics intrinsics = camera.getTextureIntrinsics();
      float[] f = intrinsics.getFocalLength(), c = intrinsics.getPrincipalPoint();
      int[] dims = intrinsics.getImageDimensions();
      JSONObject meta = new JSONObject();
      meta.put("protocol_version", 1); meta.put("session_id", id); meta.put("sequence", sequence++);
      meta.put("tracking", "TRACKING"); meta.put("projection_intrinsics", "camera_texture");
      meta.put("units", "meters"); meta.put("coordinate_system", "arcore_scan_anchor_opengl_y_up");
      meta.put("pose_reference_id",id);meta.put("pose_reference_tracking","TRACKING");
      meta.put("min_depth_mm", 200); meta.put("max_depth_mm", 5000);
      meta.put("depth_width", w); meta.put("depth_height", h);
      meta.put("frame_timestamp_ns", Long.toString(frame.getTimestamp()));
      meta.put("depth_timestamp_ns", Long.toString(depth.getTimestamp()));
      meta.put("full_depth_usable", currentFull);
      meta.put("input_quality",quality.status);
      meta.put("raw_timestamp_ns", Long.toString(raw.getTimestamp()));
      meta.put("confidence_timestamp_ns", Long.toString(confidence.getTimestamp()));
      meta.put("depth_intrinsics_fx_fy_cx_cy", array(new float[] {f[0]*w/dims[0], f[1]*h/dims[1], c[0]*w/dims[0], c[1]*h/dims[1]}));
      meta.put("camera_translation_m", array(reference.cameraRelative.getTranslation()));
      meta.put("camera_rotation_xyzw", array(reference.cameraRelative.getRotationQuaternion()));
      meta.put("camera_world_translation_m", array(reference.cameraWorld.getTranslation()));
      meta.put("camera_world_rotation_xyzw", array(reference.cameraWorld.getRotationQuaternion()));
      meta.put("anchor_world_translation_m", array(reference.anchorWorld.getTranslation()));
      meta.put("anchor_world_rotation_xyzw", array(reference.anchorWorld.getRotationQuaternion()));
      rgb.attachMetadata(meta);
      meta.put("capture_requested_interval_ms", captureIntervalMs);
      meta.put("capture_copy_elapsed_ms", SystemClock.elapsedRealtime()-now);
      final String target = address, code = token;
      network.execute(() -> {
        try {
          if (!sessionId.equals(id)) return;
          byte[] jpeg = rgb.referenceJpeg(); meta.put("jpeg_bytes", jpeg.length);
          meta.put("capture_to_packet_elapsed_ms", SystemClock.elapsedRealtime()-now);
          byte[] json = meta.toString().getBytes(StandardCharsets.UTF_8);
          ByteArrayOutputStream bytes = new ByteArrayOutputStream();
          try (DataOutputStream out = new DataOutputStream(bytes)) {
            out.writeBytes("RSC1"); out.writeInt(json.length); out.write(json);
            out.write(depths); out.write(raws); out.write(confidences); out.write(rgb.alignedRgb()); out.write(jpeg);
          }
          long uploadStartedMs = SystemClock.elapsedRealtime();
          JSONObject result = post(target, code, "/v1/frame", bytes.toByteArray(), true);
          Log.i("LiveScan", "Uploaded sequence="+meta.getInt("sequence")+", fullCurrent="+currentFull
              +", fullAgeNs="+(frameTime(meta)-depthTime(meta))+", voxels="+result.getInt("voxels")
              +", requestedIntervalMs="+captureIntervalMs+", captureCopyMs="+meta.getLong("capture_copy_elapsed_ms")
              +", uploadRttMs="+(SystemClock.elapsedRealtime()-uploadStartedMs));
          String uploaded = "무선 전송 "+result.getInt("frames")+"장 · 누적 "+result.getInt("voxels")+"복셀\n"
              +(quality.status.equals("FULL_ONLY") ? "Full 보간만 갱신 중 · Raw 근거 부족" : "새 깊이 수신 · 형상 정확도는 별도 확인이 필요해요");
          activity.runOnUiThread(() -> {
            if (!closed && sessionId.equals(id) && trackingPauseSince < 0) status.setText(uploaded);
          });
        } catch (Exception e) { fail(id, e); }
        finally { busy.set(false); }
      });
    } catch (NotYetAvailableException | NotTrackingException e) {
      busy.set(false); message("깊이·사진 대기 · 무늬가 있는 밝은 장면을 천천히 비춰 주세요");
    } catch (Exception e) { busy.set(false); fail(id, e); }
  }

  private static byte[] copy(Image image, int bytesPerPixel) {
    Image.Plane plane = image.getPlanes()[0]; ByteBuffer buffer = plane.getBuffer().duplicate();
    int base = buffer.position(), w = image.getWidth(), h = image.getHeight();
    byte[] result = new byte[w*h*bytesPerPixel];
    for (int y=0; y<h; y++) for (int x=0; x<w; x++) for (int b=0; b<bytesPerPixel; b++)
      result[(y*w+x)*bytesPerPixel+b] = buffer.get(base+y*plane.getRowStride()+x*plane.getPixelStride()+b);
    return result;
  }

  private static JSONArray array(float[] values) throws org.json.JSONException {
    JSONArray out = new JSONArray(); for (float v : values) out.put(v); return out;
  }

  private static long frameTime(JSONObject meta) throws org.json.JSONException { return Long.parseLong(meta.getString("frame_timestamp_ns")); }
  private static long depthTime(JSONObject meta) throws org.json.JSONException { return Long.parseLong(meta.getString("depth_timestamp_ns")); }

  private static JSONObject post(String target, String code, String path, byte[] body, boolean binary) throws Exception {
    HttpURLConnection connection = (HttpURLConnection)new URL(target+path).openConnection();
    try {
      connection.setInstanceFollowRedirects(false); connection.setConnectTimeout(4000); connection.setReadTimeout(8000);
      connection.setRequestMethod("POST"); connection.setDoOutput(true);
      connection.setRequestProperty("Authorization", "Bearer "+code);
      connection.setRequestProperty("Content-Type", binary ? "application/octet-stream" : "application/json");
      connection.setFixedLengthStreamingMode(body.length);
      try (java.io.OutputStream out = connection.getOutputStream()) { out.write(body); }
      int response = connection.getResponseCode();
      if (response != 200) throw new IOException("PC 응답 "+response+" · 연결 코드 또는 새 스캔 상태를 확인해 주세요");
      try (java.io.InputStream in = connection.getInputStream()) {
        ByteArrayOutputStream out = new ByteArrayOutputStream(); byte[] buffer = new byte[1024]; int n;
        while ((n=in.read(buffer))!=-1) { if (out.size()+n > 8192) throw new IOException("Response too large"); out.write(buffer,0,n); }
        return new JSONObject(out.toString("UTF-8"));
      }
    } finally { connection.disconnect(); }
  }

  private void fail(String id, Exception e) {
    Log.w("LiveScan", "Live transfer failed", e);
    if (!sessionId.equals(id)) return;
    stop("무선 스캔 중단: "+e.getClass().getSimpleName());
    message("무선 연결 실패 · PC 실행·같은 Wi-Fi·연결 코드를 확인한 뒤 다시 시작해 주세요\n"+e.getMessage());
  }

  private void message(String text) { activity.runOnUiThread(() -> { if (!closed) status.setText(text); }); }
}
