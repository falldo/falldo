# DA3-Small 로컬 CPU 구동 확인

2026-11-25. 사용자 요청은 개인 PC에서 실제 구동되는지 확인하는 것이다. 설치 성공을 추론 성공 또는 형상 개선으로 보고하지 않는다. 기존 ARCore 앱/수신기·shape-env·fusion-env는 변경하지 않는다.

## 목적과 범위

- 고정한 공식 소스/Small 가중치를 로컬 CPU에서 실행한다.
- 기존 촬영의 `dc2139749b474e0cba266031deb06879/objects/0037/reference.png` 한 장을 사용한다. 사진 외부 업로드 없음.
- 252 해상도로 기동 후 504 해상도로 실제 처리 시간을 확인한다. 입력 수는 한 장이고 사진 방향은 원본 유지한다.
- 유한한 양수 깊이·신뢰도·카메라 배열을 검사하고 NPZ와 GLB를 저장한 뒤 GLB를 다시 읽는다.
- 카메라 자세를 제공하지 않는 DA3 단독의 기동 검사다. 다중 시점/ARCore 병용/실측 크기/형상 정확도·실시간 갱신 성공과 구분한다.

## 준비

시스템에 확인된 Python은 3.14여서 작업 폴더 안에 uv 0.13.10·관리형 Python 3.12.16과 `da3-env`를 별도로 준비했다. 공식 PyTorch CPU 배포를 사용한다. 전체 GPU/서버/벤치마크 패키지를 무조건 설치하지 않고, 현재 공식 코드의 API/CPU fallback에 필요한 의존성을 별도 환경에 설치한다.

- 소스: [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3), commit `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`.
- 가중치: [DA3-SMALL](https://huggingface.co/depth-anything/DA3-SMALL), revision `e08cab65ca0ec38e7826075418411ab90cab4da3`, 모델 카드 Apache 2.0.
- `model.safetensors`: 137,248,940 bytes, SHA256 `364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf`.
- 소스·가중치·Python·환경·결과는 `.local-output/`에 분리하며 Git에서 제외한다. 체크아웃에는 원본 LICENSE를 보존한다.
- 프로젝트 실행/검증 래퍼: `tools/experiments/da3_smoke.py`. 추론 모델/내보내기 구현은 공식 코드이며, 프로젝트가 모델을 자체 구현했다고 주장하지 않는다.

## 결과

**실제 CPU 추론과 출력 재검사 통과.** 원본 소스 수정 없이 저장된 실제 사진 한 장으로 실행했다. Python 3.12.16 / PyTorch 2.10.0+cpu / NumPy 1.26.4, CPU 연산 스레드 4개, CUDA 사용 불가를 확인했다. Small 로컬 모델 로드는 약 1.17초였다. 이 값과 아래 시간은 패키지 설치/최초 라이브러리 import·폰트 캐시 생성을 포함하지 않는다.

| 처리 입력 해상도 | 모델 forward | 전처리 포함 추론 | GLB 내보내기 | 프로세스 최고 작업집합 |
| --- | ---: | ---: | ---: | ---: |
| 252×140 | 1.12초 | 1.29초 | 0.78초 | 약 731MB |
| 504×280 | 5.19초 | 5.34초 | 0.11초 | 약 800MB |

각 해상도는 같은 프로세스에서 위 순서로 한 번씩 실행했다. 통계적인 벤치마크/지속 부하 검사나 초당 여러 장의 실시간 처리 보장은 아니다. 메모리는 Windows 프로세스 peak working set이며 전체 시스템 메모리나 다중 시점 추론의 메모리 사용량이 아니다.

두 실행 모두 깊이/신뢰도/내부·외부 파라미터/처리 RGB 배열이 비어 있지 않고 유한한 것을 확인했다. 깊이는 양수이며 상수 영상이 아니었다. 원래 부동소수 배열을 NPZ로 저장했고, 공식 GLB 출력도 다시 불러와 유한한 점군/좌표를 확인했다. GLB는 게임용 충돌 메시가 아니라 점군이다. 상대 깊이 범위는 각각 약 0.82~1.21 / 0.67~1.73이지만 **미터 단위로 해석하지 않는다.**

실제 보고서/파일 해시: `.local-output/da3-smoke/report.json`. 공식 소스 수정 여부 false, 가중치 리비전/입력 사진 해시/출력 파일 해시/시간을 보존한다. 검증 기록은 `validation.json`, 실제 사진과 상대 깊이의 비교 그림은 `preview.png`다. `252/`와 `504/`에는 `prediction.npz`, `processed_rgb.png`, `relative_depth.png`, `scene.glb` 등이 있다. 실물 정확도·형상 품질·미터 축척·ARCore 병용/다중 시점·3DGS 렌더링은 아직 검증하지 않았다.

공식 모델 카드의 약 0.08B 표기와 달리, 이번 고정 체크포인트/구성의 실제 고유 파라미터 수는 34,299,463으로 계산됐다. 모델 이름과 소스/가중치 리비전을 기준으로 결과를 기록한다. 파일 크기나 카드의 숫자로 속도/메모리를 추정하지 않았다.

## 설치 범위·초기 문제

전용 환경을 만들고 CPU PyTorch와 API가 import하는 의존성만 설치했다. `tools/requirements/requirements-da3-cpu.txt`는 그 환경의 실제 버전 기록이다. 소스는 고정 체크아웃을 경로로 읽는다. 공식 패키지의 모든 의존성/CLI/서버/벤치마크를 설치한 것과 구분한다. xformers는 공식 코드의 PyTorch fallback을 사용하고, gsplat은 설치하지 않았다. 따라서 3DGS 미설치 경고는 나오지만 이번 깊이/GLB 경로를 막지 않았다.

첫 import에서 Matplotlib이 사용자 프로필의 폰트 캐시 저장 권한 경고를 냈다. 후속 실행용 래퍼는 `MPLCONFIGDIR`을 작업 폴더 안으로 지정한다. 시스템 HOME/사용자 프로필 경로를 변경하지 않는다. 의존성 다운로드는 약 6분이 걸린 단계도 있었으며, 이를 모델 추론 시간과 혼용하지 않는다.

체크포인트 검증 시 모든 state_dict 이름과 파일 이름이 1:1이라고 가정한 첫 검사는 실패했다. 공식 보조 헤드의 LayerNorm 객체가 네 수준에서 공유돼 파일은 중복 별칭 6개를 저장하지 않는 구조였다. 저장공간 포인터가 실제 같은지 확인하고 모든 고유 체크포인트 텐서가 로드된 값과 일치하는지 별도로 검사한다. 별칭 외에 누락/불일치가 있으면 허용하지 않는다.

## 재현 명령

현재 준비된 환경/소스/가중치가 있는 PC에서:

```powershell
.local-output/da3-env/Scripts/python.exe -m tools.experiments.da3_smoke --image .local-output/live-scans/dc2139749b474e0cba266031deb06879/objects/0037/reference.png --resolutions 252 504
```

새 환경은 별도 Python 3.12 가상환경을 만든 뒤 `tools/requirements/requirements-da3-cpu.txt`를 설치하고 위 리비전의 소스/가중치를 각 로컬 폴더에 준비한다. 개인 사진과 환경/모델은 저장소에 포함하지 않는다. 다른 사진은 `--image`, 출력 폴더는 `--output`으로 지정할 수 있다.

구동 확인의 목적은 달성했다. 다음은 고정한 다중 시점 입력으로 ARCore 단독/DA3 단독/자세 조건부 DA3를 비교하는 별도 품질 검증이다. 이번 결과만으로 기존 스캐너를 교체하지 않았다.
