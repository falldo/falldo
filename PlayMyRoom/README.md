# PlayMyRoom · 휴대폰으로 만드는 3D 공간

안드로이드 휴대폰으로 방을 한 번 촬영하면 Windows PC에서 가구와 공간 배치를 3D로 돌려 볼 수 있습니다. 촬영한 사진과 깊이 데이터는 같은 Wi-Fi를 통해 내 PC에 저장됩니다.

**[Android 앱 다운로드](downloads/RoomScan.apk?raw=true) · [Windows 64비트 프로그램 다운로드](downloads/RoomScan.exe?raw=true)**

## 내 방 촬영하기

1. PC와 ARCore 깊이 기능을 지원하는 안드로이드 휴대폰을 같은 Wi-Fi에 연결합니다.
2. PC에서 **RoomScan.exe**를 실행하고 상단의 **휴대폰 연결**을 누릅니다. 프로그램이 이 PC의 Wi-Fi 주소와 연결 코드를 자동으로 표시합니다. 방화벽이 물으면 개인 네트워크에서 연결을 허용합니다.
3. 휴대폰에 **RoomScan.apk**를 설치하고 카메라 권한을 허용합니다. 앱에서 **PC 연결**을 열고 PC에 표시된 주소 전체(포트 포함)와 코드를 입력합니다.
4. **무선 스캔 시작**을 누르고 가구와 모서리가 앞 장면과 겹치도록 천천히 옆으로 움직입니다. PC 하단에 **스캔 중**과 받은 장수가 표시됩니다. 추적이 중단되면 멈추고 직전에 찍은 곳을 다시 비춥니다.
5. **무선 스캔 종료**를 누릅니다. 프로그램 창에서 촬영 미리보기를 회전·확대할 수 있습니다. 원본은 `%LOCALAPPDATA%\RoomScan\.local-output\live-scans`에 저장됩니다.

촬영 중에는 휴대폰 깊이로 미리보기를 만듭니다. 저장한 사진 전체로 복셀을 만들려면 최초 한 번 DA3 모델을 준비하고 **3D 생성**을 누릅니다. 저장된 복셀을 다시 보려면 **스캔·결과 열기**를 누릅니다. 프로그램은 Windows 10/11의 Microsoft Edge WebView2 Runtime을 사용합니다. [DA3 설치와 실행 방법](docs/guides/desktop-da3.md)

## 데모와 현재 품질

휴대폰 없이 예제를 보려면 소스 폴더에서 `python pc-viewer/serve.py`를 실행하고 [3D 데모](http://127.0.0.1:8765/?demo=1)를 엽니다. 아래 화면은 뷰어 조작을 보여 주는 합성 예제입니다.

![3D 뷰어 실제 예시](docs/images/roomImage.png)
![3D 뷰어 실제 예시2](docs/images/roomImage2.png)
![합성 책상과 상자를 표시한 3D 뷰어](docs/images/stage-4-viewer-demo.png)


실제 방 한 곳의 사진 99장을 모두 사용한 비교에서, 복원에 쓰지 않은 센서 깊이와의 중앙 오차가 34.2cm에서 2.0cm로 줄었습니다. 일부 천장과 가려진 가구의 형태에는 여전히 빈틈이나 왜곡이 남습니다. [개발 기록](docs/history/progress.md)

## 소스와 출처

`android-capture/`는 촬영 앱, `pc-viewer/`는 수신기와 뷰어, `tools/`는 복원 도구, `tests/`는 검증 코드입니다. Google ARCore 샘플, Depth Anything 3, Three.js 등을 사용했습니다. 프로젝트 코드는 Apache 2.0으로 공개하며 외부 코드와 모델에는 각 배포자의 라이선스가 적용됩니다. [오픈소스 출처](docs/references/README.md) · [라이선스](LICENSE) · [개발 문서](docs/README.md)
