# 1단계 휴대폰 카메라 화면 실행

S25 FE에서 Google 공식 ARCore `HelloAR Java` 샘플을 실행해 후면 카메라 영상이 갱신되는지 확인한다. 이 단계의 완료 기준은 앱에서 실제 카메라 영상이 보이는 것이다.

실행 프로젝트는 저장소의 `android-capture` 폴더에 준비했다. 원본과 수정 범위는 [출처 기록](../../android-capture/UPSTREAM.md)에 있다. 카메라·ARCore 실행 확인 후 다음 단계에서 위치 추적과 깊이 데이터를 확인한다.

## 1 PC에 Android Studio 설치

1. [Android Studio 공식 다운로드](https://developer.android.com/studio)에서 Windows용 안정 버전을 설치한다.
2. 첫 실행의 설치 마법사에서 Android SDK 설치를 진행한다. 실제 S25 FE를 사용하므로 가상 기기를 새로 만들 필요는 없다.
3. 샘플에서 요청하는 Android SDK Platform 37이 없으면 SDK Manager 또는 프로젝트의 설치 안내로 추가한다. Java는 Android Studio에 포함된 JDK를 우선 사용한다.

Android Studio에서 SDK를 선택하면 현재 PC의 설치 경로가 `local.properties`에 설정된다.

## 2 S25 FE 연결 준비

1. 휴대폰에서 **설정 → 휴대전화 정보 → 소프트웨어 정보 → 빌드번호**를 연다.
2. 빌드번호를 7번 눌러 개발자 옵션을 활성화하고, 본인 인증이 나오면 진행한다.
3. **설정 → 개발자 옵션 → USB 디버깅**을 켠다.
4. 데이터 전송이 가능한 USB 케이블로 PC에 연결하고 휴대폰 잠금을 해제한다.
5. 휴대폰의 **USB 디버깅 허용** 창에서 이 PC 연결을 허용한다.

메뉴 위치나 이름은 OS 버전에 따라 조금 다를 수 있다. [Android의 개발자 옵션 안내](https://developer.android.com/studio/debug/dev-options)와 [실제 기기 연결 안내](https://developer.android.com/studio/run/device)를 참고한다. USB 디버깅이 비활성화돼 있거나 Android Studio에 기기가 보이지 않으면 표시된 상태·문구를 확인해 원인에 맞게 처리한다.

## 3 준비한 프로젝트 열기

Android Studio 시작 화면에서 **Open**을 누르고 아래 폴더를 선택한다.

```text
<프로젝트 폴더>\android-capture
```

`app` 하위 폴더나 전체 `ossTermproject` 폴더 대신 `android-capture` 폴더를 연다. 프로젝트에 포함된 Gradle Wrapper로 동기화하고, 누락된 SDK 패키지가 안내되면 설치한다. 이 과정에서 인터넷 연결과 개발 도구 다운로드가 필요하다. SDK 라이선스 안내는 설치 화면에서 확인한다.

## 4 휴대폰에서 실행

1. Android Studio의 실행 대상에서 연결된 S25 FE를 선택한다.
2. 실행 구성 `app`을 선택하고 **Run ▶**을 누른다.
3. 앱 빌드와 설치가 끝나면 휴대폰의 `HelloAR Java` 앱을 확인한다.
4. 카메라 권한 요청에는 **앱 사용 중에만 허용**을 선택한다.
5. Google Play Services for AR 설치·업데이트 안내가 뜨면 앱의 안내에 따라 진행한다.
6. 밝은 곳에서 휴대폰을 천천히 움직이며 영상이 갱신되는지 확인한다.

이 순서는 [Google ARCore Android 빠른 시작](https://developers.google.com/ar/develop/java/quickstart)의 공식 샘플 실행 경로를 따른다. 실제 실행 중 오류가 나면 실패한 단계와 첫 오류 문구를 기록한다.

## 완료 기준과 현재 상태

- [x] 공식 샘플 소스 준비와 출처·라이선스 보존
- [x] 카메라 권한 요청과 카메라 배경 렌더링 코드의 존재 확인
- [x] Android Studio와 필요한 SDK 설치 확인
- [x] Gradle 동기화와 앱 빌드 성공 (`:app:assembleDebug --offline` 성공)
- [x] S25 FE에 설치·실행 (ADB에서 실행 프로세스 확인)
- [x] 실제 후면 카메라 영상 표시 확인 (사용자 확인 및 실행 화면 확인)

1단계는 완료했다. 사용자는 카메라가 켜진 상태에서 다음 구현으로 진행하고, 인식 여부는 수치로 확인하기로 했다. 다음은 [2~3단계 수집 데이터 확인](stage-2-3-capture-diagnostics.md)이다. 카메라 실행 완료와 추적·깊이의 정확도 검증은 구분한다.

2026년 11월 22일 사용자가 카메라 화면과 `Searching for surfaces...` 문구를 보고했다. 평면은 아직 보이지 않는다고 했다. 이 문구는 샘플에서 추적 초기화 중이거나 추적 중인 평면이 없을 때 모두 표시된다. 원인 구분을 위해 `HelloArActivity`에 초당 1회 `AR status` 진단 로그를 추가했다. 초기 로그에는 추적 초기화 및 카메라·IMU 시간 동기화 오류가 있었지만, 이 로그만으로 원인을 확정하지 않는다. 평면 인식과 깊이 데이터 취득은 별도로 확인한다.

진단 앱 빌드·업데이트·재실행 후 로그에서 `TRACKING, reason=NONE, planes=2`와 `planes=3`을 확인했다. 평면 검출은 일부 성공했으나 TRACKING과 PAUSED가 반복되므로 추적 안정성 및 화면 표시 성공은 미확인 상태다. 깊이 데이터 취득 성공으로 간주하지 않는다.

## 도구 선택 기록

Google의 `ARCore Depth Lab`은 공개 앱과 저장소가 현재 활발히 유지보수되지 않고, 최신 기기의 Play 스토어 다운로드 제한도 보고돼 있다. 공식 GitHub `2.0.0` 릴리스에서는 소스 아카이브만 확인했다. 이번 실행은 유지보수 중인 ARCore Android SDK의 공식 샘플로 진행한다.

- [Depth Lab 원본 설명](https://github.com/googlesamples/arcore-depth-lab)
- [Play 스토어 다운로드 제한 보고](https://github.com/googlesamples/arcore-depth-lab/issues/58)
- [공식 2.0.0 릴리스 파일](https://github.com/googlesamples/arcore-depth-lab/releases/expanded_assets/2.0.0)
- [ARCore Android SDK 1.57.0 릴리스](https://github.com/google-ar/arcore-android-sdk/releases/tag/1.57.0)

이 샘플은 1단계 카메라와 후속 ARCore 기능 확인용이다. 최종 공간 수집 도구와 내보내기 구성은 스캔 품질을 확인하면서 정한다.
