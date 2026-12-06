# 개발 및 검증 기록

| 단계 | 실제 확인한 범위 |
| --- | --- |
| 휴대폰 카메라와 깊이 | ARCore 샘플을 확장해 실기기에서 사진·깊이·자세 저장. [기준 좌표](scan-reference-anchor.md) · [입력 검사](input-depth-liveness.md) |
| Wi-Fi 수집과 PC 보기 | 케이블을 뺀 상태에서 실기기 입력을 받고 PC에서 복셀 지도 확인. [무선 스캔](../guides/wireless-live-scan.md) |
| 공식 데이터 복원 실험 | 책상과 실내 장면에서 깊이, 복셀, 물체 구분을 비교. 가는 형상 단절과 관측되지 않은 표면이 남았다. [공식 데이터 비교](da3-room-quality-review.md) |
| 실제 방 자동 복원 | 99장 DA3 결과의 큰 공백이 16장보다 줄었다. 천장과 가구 윤곽은 품질 기준 미달이다. [실제 방 비교](reconstruction-strategy-reset.md#우리-방-da3-99장-전체) |
| 최종 배포 | Android 촬영 앱과 Windows 3D 뷰어. [사용법](../../README.md) |

날짜별 세부 작업과 비교 기준은 [진행 기록](progress.md), 실패한 접근과 검증 결과는 [복원 전략 재검토](reconstruction-strategy-reset.md)에 보관한다. 기록의 localhost 버전 링크는 해당 캡처·실험 데이터를 보유한 작업 PC에서 열린다.


