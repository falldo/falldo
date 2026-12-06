# ARCore 샘플 출처와 수정 기록

이 폴더는 Google 공식 ARCore Android SDK의 `samples/hello_ar_java`를 복사한 1단계 실행용 샘플이다. 카메라 화면과 ARCore 기기 동작을 확인하는 데 사용한다. 이 샘플의 카메라·렌더링·AR 동작 코드를 사용자나 본 프로젝트가 새로 작성한 것으로 표시하지 않는다.

- 원본 저장소: https://github.com/google-ar/arcore-android-sdk
- 원본 경로: `samples/hello_ar_java`
- 확인한 릴리스: `1.57.0`
- 복사한 커밋: `204ddfd1715eb0cb775bf7528c9aee9d93cd4d4a`
- 샘플 소스 라이선스: Apache License 2.0. 원본 `LICENSE`를 이 폴더에 함께 보관한다. 이 파일에는 SDK 바이너리와 의존성의 별도 조건도 포함돼 있다.
- Gradle이 가져오는 ARCore AAR와 Google Play Services for AR 런타임에는 Google의 ARCore 추가 이용약관 등이 적용된다. 샘플 소스의 공개 라이선스와 구분한다.
- 원본 저작권 표시: 각 소스 파일의 Google LLC 저작권과 라이선스 헤더를 유지한다.

## 로컬 수정

- `gradle.properties`에 `android.overridePathCheck=true`를 추가했다. 한글이 포함된 Windows 작업 경로에서 Android Gradle Plugin의 경로 검사를 우회하기 위한 설정이다. 실제 빌드 호환성은 SDK 설치 후 확인한다.
- 출처를 설명하는 이 파일과 `LICENSE`를 샘플 폴더에 추가했다.
- `CaptureDiagnostics.java`를 추가하고 `HelloArActivity.java`에서 호출한다. 추적 상태·실패 사유, 위치·방향, 최근 최대 40개 진단 표본 중 추적 표본 수, 평면·특징점 수, 자동 깊이 지원 여부, 깊이 수신·해상도·유효 픽셀 비율·Z 범위·중앙 Z를 0.25초 이상 간격으로 표시한다. 추적 중단 시 현재 위치·방향·깊이를 유효한 값으로 표시하지 않는다.
- `activity_main.xml`과 `strings.xml`에 진단 패널과 설정 버튼 설명을 추가했다. 카메라와 평면 렌더링은 원본을 사용한다. 애플리케이션 ID와 표시 이름 `HelloAR Java`는 원본 상태를 유지한다.
- 진단용 깊이 취득은 원본의 시각화 설정과 독립적으로 수행한다. 깊이·점군 리소스를 사용 직후 닫으며, 화면 갱신은 메인 스레드에서 수행한다.
- 1초 이상 간격의 로그에는 추적 상태·사유·평면·특징점 수와 깊이 수신 여부·표본 수·중앙 Z·유효 비율만 남긴다. 카메라 영상과 위치·방향 좌표는 로그에 기록하지 않는다. 스캔 파일 저장 기능은 아직 없다.
- 추적 장애 원인 분리를 위해 실행 Intent의 `tracking_only`(깊이 비활성), `sensor_probe_only`(ARCore 없이 센서만 확인), `probe_sensors`(ARCore와 직접 센서 리스너 병행) 옵션을 추가했다. 실기기에서 OFF 재현·ON 회복을 확인한 뒤 `probe_sensors`는 기본 켜짐으로 변경했다. 나머지 두 옵션은 기본 꺼짐이다. `probe_sensors=false`로 보조 처리를 끄고 비교할 수 있다.
- `SensorRateProbe.java`는 Android SensorManager로 비보정 가속도·자이로를 직접 등록하고, 이벤트 개수·타임스탬프로 수신 빈도를 기록한다. 요청 주기는 10ms와 해당 센서 최소 주기 중 큰 값이다. onPause에서 해제한다. 센서 값으로 자세를 직접 추정하거나 ARCore에 자세를 주입하는 기능이 아니다. 광범위한 기기에서 검증된 해결책으로 표시하지 않는다.
- 실기기에서는 ARCore의 센서 등록 오류와 6.25Hz 수신이 관찰됐다. 병행 리스너 등록 후 ARCore 누적 이벤트 수가 약 125Hz로 늘고, 밝은 장면에서 추적 표본 40/40과 평면 표시·0.5m 부근 깊이를 확인했다. 센서 등록 오류 자체를 SDK 내부에서 고친 것은 아니며, 실제 길이 정확도·장시간 안정성과 다른 기기 호환성은 추가 검증 대상이다. 카메라 촬영 중 병행 센서를 유지하는 전력 영향은 측정하지 않았다.
- 11월 23일 `DepthPointProjector.java`와 `DepthSnapshotCapture.java`를 추가했다. 일반 깊이 한 프레임을 GPU 텍스처 내부 파라미터·카메라 자세로 3D 점으로 변환하고 PLY·깊이 바이너리·메타데이터를 앱 전용 저장소에 저장한다. 렌더링 스레드에서 현재 입력을 복사하고 파일 쓰기는 별도 스레드에서 수행한다. 레이아웃과 문자열에 캡처 버튼·상태를 추가했다. 물체 식별·다중 시점 누적·메시 생성은 포함하지 않는다.
- 좌표 변환 기준은 [Google Raw Depth codelab](https://codelabs.developers.google.com/codelabs/arcore-rawdepthapi)을 참고했다. 실제 사용 데이터는 일반 자동 깊이이며 Raw Depth·신뢰도 처리를 구현한 것으로 표시하지 않는다. 직접 구현한 파일 변환 검사와 PC 도구는 [4단계 안내](../docs/guides/stage-4-single-frame-point-cloud.md)에 기록한다.

## 실행 환경

11월 23일 `RgbSnapshot.java`·`YuvPixels.java`로 같은 Frame의 CPU 영상과 깊이 범위 RGB 저장을 추가했다. 깊이→CPU 영상 변환은 [Google 개발자 안내](https://developers.google.com/ar/develop/java/depth/developer-guide#converting_coordinates_between_camera_images_and_depth_images)의 API 사용 방식에 따른다. stride를 고려한 근사 YUV 변환·PNG 저장·메타데이터 버전 3·PC 사진 대응 처리는 로컬 구현이다. 세부·검증 범위는 [사진/점군 대응](../docs/history/rgb-point-correspondence.md)에 기록한다.

11월 23일 비교 캡처 시간 초과 후 획득 단계별 대기 상태·로그를 추가했다. 실기기에서 Raw·신뢰도 시각의 불일치를 확인해 불필요한 시각 동등성 조건을 제거하고 같은 Frame API의 대응 관계를 메타데이터에 기록한다. 원본의 일반 Snackbar 안내는 캡처 패널 내부 TextView로 옮겨 버튼·상태 겹침을 없앴고 실기기 화면을 확인했다. 치명 오류 안내 경로는 유지한다.

11월 23일 후속 A단계에서 `RawDepthComparison.java`와 `SnapshotFiles.java`를 추가했다. 같은 프레임의 Full/Raw·신뢰도를 복사해 일반·Raw·신뢰도 필터 PLY와 원본 바이너리를 저장한다. `DepthPointProjector`에는 부호 없는 신뢰도 기준 필터를 추가했다. 초기 기준 128은 정확도 보장이 아닌 비교 설정이다. PC 가져오기·검사·뷰어에 버전 2 비교 파일을 지원하며 [비교 안내](../docs/history/raw-depth-comparison.md)에 세부를 기록한다.

복사한 빌드 설정은 Android SDK Platform 37, Android Gradle Plugin 9.3.0, Gradle 9.5.1, ARCore 1.57.0을 사용한다. Java 소스 수준은 17이다. Gradle 실행 JDK는 설치한 Android Studio의 기본 Embedded JDK를 우선 사용한다.

2026년 11월 22일 Android Studio와 `C:\Android\Sdk` 설치를 확인했다. Embedded JDK와 기존 Gradle 캐시를 사용한 `:app:assembleDebug --offline` 빌드가 성공했다. S25 FE에 설치·실행하고 진단 패널 표시 및 160×90 깊이 수신을 확인했다. 추적은 TRACKING과 PAUSED를 반복하고, 책상 근처 촬영에서 중앙 Z 약 21m가 관찰됐다. 데이터 수신과 추정 정확도는 구분하며, 품질 검증은 미완료다. 실행 순서는 [1단계 안내](../docs/guides/stage-1-camera-preview.md), 수치 해석은 [2~3단계 안내](../docs/guides/stage-2-3-capture-diagnostics.md)를 따른다.

## 2026-11-24 wireless scan extension

Added project-owned `LiveDepthStream.java`, reference JPEG/RGB packet export in `RgbSnapshot`, Activity lifecycle hooks and network controls. The sample's camera/pose/depth APIs remain the source of observations; the project implements the bounded packet pipeline, same-frame pairing, session IDs, pairing settings, tracking-loss stop, LAN permission and LAN-only destination validation. HTTP is enabled for this local prototype and is not a production encrypted transport. No upstream SDK binary was modified. See [wireless scan documentation](../docs/guides/wireless-live-scan.md).

Added project-owned `DepthFrameGate.java`: scan-input freshness/coverage policy and an eight-second stale-input watchdog. `LiveDepthStream` skips unusable inputs and explains Full-only evidence; `CaptureDiagnostics` shows depth age/`STALLED` and labels API calls as lookups instead of new measurements. The thresholds are project policies, not ARCore accuracy guarantees. No SDK/runtime or sensor system setting was changed. See [input checks](../docs/history/input-depth-liveness.md).

Added project-owned `ScanReference.java` around ARCore's documented `Session.createAnchor`, `Anchor.getPose`, `Pose.inverse/compose`. Wireless camera poses are expressed relative to a single nearby scan reference and include current world poses for verification. The PC rejects reference changes or inconsistent transforms. This corrects a persistent-coordinate assumption; it is not a claim that sensor/SLAM errors disappear. See [reference coordinates](../docs/history/scan-reference-anchor.md).

## 2026-11-25 capture-cadence diagnostic

`LiveDepthStream` retains the default 700 ms requested interval and adds an explicitly configured 200 ms comparison profile through `live_interval_ms`. The project USB pairing script can set that profile. Actual cadence is not guaranteed: one-packet backpressure, tracking/freshness gates and same-frame RGB/depth/pose acquisition remain in place. New packet fields record requested interval, copy time and time to packet creation; upload round-trip time is logged. This changes project scheduling/instrumentation, not ARCore's internal depth or camera rate. See [input/geometry diagnosis and acceptance limits](../docs/history/geometry-diagnosis.md).
