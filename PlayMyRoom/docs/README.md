# 프로젝트 문서

| 문서 | 내용 |
| --- | --- |
| [앱 설치](guides/stage-1-camera-preview.md) | Android 프로젝트 빌드와 휴대폰 설치 |
| [무선 스캔](guides/wireless-live-scan.md) | PC 연결, 촬영, 저장 |
| [한 장면 보기](guides/stage-4-single-frame-point-cloud.md) | 저장한 사진과 깊이를 PC에서 확인 |
| [DA3 로컬 실행](guides/da3-local-run.md) | Small 모델 설치 및 단일 입력 실행 |
| [개발·검증 기록](history/README.md) | 작업 단계, 비교 결과, 남은 문제 |
| [참고자료와 라이선스](references/README.md) | 사용한 샘플, 라이브러리, 모델, 데이터 |
| [Git 작업과 제출](guides/git-workflow.md) | 기능별 커밋 및 제출 ZIP 생성 |

## Python 도구

저장소 루트에서 `python -m tools.<분류>.<이름>` 형식으로 실행한다. 도구별 추가 패키지는 `tools/requirements/`에 있다.

| 분류 | 역할 |
| --- | --- |
| `tools/capture/` | 스캔 가져오기, 내보내기, 동영상 입력 |
| `tools/geometry/` | 깊이 좌표 변환, 표면과 복셀 처리 |
| `tools/reconstruction/` | 여러 시점 통합 및 방 단위 복원 |
| `tools/objects/` | 영역 분할, 물체별 관측 연결과 형태 추정 |
| `tools/experiments/` | 입력·알고리즘·출력 비교 및 품질 확인 |

이전에 만든 비교 결과는 해당 데이터가 준비된 PC에서 아래 명령으로 연다. 버전과 결과는 [복원 실험 기록](history/reconstruction-strategy-reset.md)에 정리했다.

```powershell
python tools/serve_da3_room.py --bundle .local-output/da3-demo-level/viewer --port 8772
```


[Windows 프로그램으로 DA3 복원하기](guides/desktop-da3.md)
