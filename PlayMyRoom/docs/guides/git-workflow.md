# 커밋과 과제 제출

제출 저장소는 falldo/falldo의 PlayMyRoom 폴더다. 기존 개발 경과는 [작업 기록](../history/README.md)에 남긴다. 아래 커밋은 지금 있는 코드를 실제 기능 경계로 공개하는 순서다. 현재 작성자와 날짜로 기록한다.

## 커밋 순서

| 순서 | 커밋 예시 | 넣을 것과 확인할 것 |
| --- | --- | --- |
| 1 | `chore: add license and repository exclusions` | `.gitignore`, `LICENSE`. 개인 자료와 AI 작업 폴더가 Git에서 제외되는지 확인. |
| 2 | `feat: add Android capture and Wi-Fi room viewer` | `android-capture/`, `pc-viewer/`, `tests/test_live_scan.py`, `tests/capture-math-check.mjs`, `tests/*.java`. 휴대폰 촬영·전송과 PC 브라우저 데모의 기준본. |
| 3 | `feat: add offline reconstruction and object analysis tools` | `tools/`와 나머지 테스트. 저장된 입력 분석, 복셀 생성, 물체 구분 및 비교 도구. |
| 4 | `docs: document setup, demo and source credits` | `README.md`, `docs/`. 실행 명령, 스크린샷, 구현 범위, 라이선스·출처 문서 연결 확인. |

2단계의 선택 기능인 상자 추정은 3단계 도구와 별도 모델 환경을 함께 사용한다. 각 단계에서 `git add -- <경로>`로 범위를 지정하고 `git diff --cached --stat` 및 `git diff --cached --check`로 확인한다. 팀 작업이면 각자 검증한 변경을 자신의 계정으로 커밋하고, 이후 새 수정은 검증된 단위마다 커밋·푸시한다.

## 제출

- 마감은 **2026년 12월 6일 일요일 23:59**다.
- **e-Class → 과제 → Term Project Submission**에 공개 저장소 URL과 해당 시점의 소스 ZIP을 제출한다.
- GitHub에서 공개 접근, README 실행 안내·데모 이미지, 라이선스, 참고자료를 확인한다. 제출할 커밋을 푸시한 뒤 같은 커밋으로 ZIP을 만든다.

```powershell
git rev-parse HEAD
New-Item -ItemType Directory -Force .local-output/submission
git archive --format=zip --prefix=room-scan/ -o .local-output/submission/room-scan-source.zip HEAD
```

`AGENT/`, 개인 촬영본, 모델 가중치, 작업 로그와 로컬 환경은 Git과 제출 ZIP에서 제외한다.


