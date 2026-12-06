# 사진 기반 복원과 개별 물체 구분 검증

2026-11-27. 큰 외형과 통로를 보존하는 메시, 물체의 종류와 개별 ID, 가려진 부분의 추정을 각각 확인한다. 사용자는 원시 깊이 투사만 반복하는 방식 대신 분류·예측 보정을 실질적으로 검증하고, 같은 방식이 미달하면 원인을 확인하거나 다른 방법을 비교하도록 지시했다.

첫 실행의 입력은 OpenMVS 공식 Sceaux Castle 사진 11장(2832×2128), 샘플 커밋 `8b67734532c4391604c646071938e7ac8ae9486d`다. COLMAP 4.2.1 CPU로 사진에서 카메라와 희소 구조를 추정하고, OpenMVS 2.4.0 Windows CPU 릴리스에서 밀집 복원→메시→사진을 통한 정제→텍스처를 실행한다. SIFT 추출의 최대 변 길이는 2400px이며, 밀집 공개 대조의 기본 축소 단계는 1이다. CPU 4스레드로 제한한다. 생성에 포함된 시점 3개를 단색으로 렌더해 건물의 큰 외곽과 구조를 확인한다. 이 렌더로 보류 시점 정확도나 실내 품질을 주장하지 않는다. 단계가 실패하면 로그로 이유를 찾고 그 단계에서 실제 실패를 설명한다.

공개 입력에서 동작하면 저장된 방 사진 중 기존 메시와 동일한 16장 및 보류 11번으로 사진 기반 복원을 한 번 비교할 수 있다. 이 자료의 저장 해상도는 640×360이므로 고해상도 촬영의 결과를 대신하지 않는다. 복원 해상도를 축소하는 OpenMVS 기본 옵션이 있는 경우 이 작은 입력의 원래 해상도를 유지한다. 두 결과의 외형, 큰 면 누락과 중복을 확인해 해상도·시점·시각 대응이 실제로 어떤 제약인지 기록한다.

개별 물체 대조에는 방 사진 6, 9, 10, 12, 13번의 Grounding DINO Tiny와 SAM 2.1 Tiny 결과를 사용한다. 두 시점에서 모두 보이는 COLMAP 특징 중 각 마스크가 포함하는 특징 집합을 비교한다. 같은 물리적 대상을 공유하는 후보는 같은 이름일 필요가 없다. 공통 특징 5개 이상, 공통 관측에서 IoU 0.6 이상인 상호 최선 대응으로만 ID를 잇고, 한 그룹에 같은 사진의 마스크 두 개를 넣지 않는다. 이는 보수적인 작업 기준이다. 결과는 노트북, 책상 위 상자, 휴지통과 책장의 다른 물체를 실제 사진에서 확인해 판정한다. 한 번만 나타난 마스크와 배경을 덮는 마스크는 실패나 보류 사례로 남긴다.

## 실제 방의 사진 기반 복원은 미달

- [공식 샘플](https://github.com/cdcseacave/openMVS_sample) 11장과 같은 방 16장이 각각 한 모델로 모두 등록됐다. 방 모델의 COLMAP 희소 재투영 평균은 0.46px이다. 보류 11번은 생성에서 제외했다. 보정된 훈련 카메라의 중앙값을 사용해 저장된 모델에 평가용 자세만 맞췄다. 후보 589개 중 541개가 2px 안에 들어왔고 자세 피팅의 중앙 오차는 0.52px였다. 첫 렌더에서 EXIF가 없는 보류 사진의 기본 초점거리 768px를 사용한 오류를 찾아 실제 훈련 카메라 기반 433.48px로 수정했다. 메시 자체에는 손을 대지 않았다.
- OpenMVS 공식 Windows CPU 파일의 SHA256을 [릴리스](https://github.com/cdcseacave/openMVS/releases/expanded_assets/v2.4.0)와 확인했다. 최초 실행 실패는 변환기가 입력 폴더에 상대적인 이미지 경로를 해석해 `dense/dense/images`를 찾은 오류였다. `--image-folder images`로 수정한 뒤 두 입력 모두 밀집 스테레오와 삼각형 추출을 실행했다. 공개 자료에서는 가공 전 단색 메시에서 건물의 외벽·지붕·창 구조가 보인다. `sceaux/rough-comparison.jpg`는 실제 세 카메라 시점의 사진/단색 렌더다. 지면과 지붕 일부 누락이 있다.
- 방 640×360 JPEG 16장으로 실제 텍스처 OBJ/MTL 및 표면 추출을 마쳤다. SfM 약 3.9초, 밀집 약 47.4초, 메시 약 2.6초, 정제 약 22.9초, 텍스처 약 1.4초에 실행됐다. 정제 전후 보류 이미지의 표면 광선 hit 면적은 약 85.7%로 비슷하다. 양쪽 모두 책상 아래에 큰 구멍이 남고, 노트북의 얇은 화면과 책상·책장 경계도 뭉개졌다. 얼굴 수나 텍스처 품질과 무관하게 방의 구조/게임용 판정은 실패다.
- 실패 원인을 복원 단계까지 좁혔다. 보류 이미지에서 최초 메시의 빈 픽셀 중 3px 이내에 밀집점이 투영된 비율은 4.5%였다. 면이 있는 픽셀은 71.8%였다. 이 수치는 가림 및 다른 표면의 투영을 포함하는 진단이다. 이미 밀집점이 부족해 메시만 정제해서 바닥을 복원할 수 없었다. 해상도, 관측 각도, 무늬, 가림 중 기여도는 분리 검증하지 못했다.

각 실행은 `.local-output/photo-mvs-reference/{sceaux,room16}/`에 저장된다. 공개 샘플은 밀집 복원 약 235초에 이어 857,009면의 관측 표면과 `rough-textured.obj`/MTL/텍스처까지 생성했다. 가공 전 표면의 텍스처 단계는 약 158초와 최대 작업 세트 1.28GB였다. 기본 2스케일 정제는 약 696초에 완료했다. 마지막 텍스처 단계도 약 16초에 끝났고 `refined.ply`와 `textured.obj`가 생성됐다. 이 실행은 도구 경로의 완주를 확인하며, 공개 샘플의 앞선 형상 비교는 정제 전 렌더를 기준으로 했다.

## 개별 물체 구분 결과

5장에서 2D 마스크 후보 50개를 얻었다. 공통 RGB 특징으로 34개를 12개의 후보 ID로 연결했고 16개는 연결 근거가 부족했다. 두 시점 이상이 같은 ID를 지지한 3D 희소점을 `instance-points.ply`에 ID와 함께 내보냈다. 여러 ID가 동시에 주장한 47점은 제외했다.

- 실제 노트북은 5장 모두 ID1로 이어졌고 단일 ID를 지지하는 3D 특징점 191개를 확인했다. 나란히 놓인 책 두 권은 3장에 걸쳐 ID5, ID6으로 분리됐다(공통 지지점 각각 7개). 같은 서랍은 모델이 `cabinet`과 `box`를 혼용했지만 ID4로 이어졌다.
- 작은 책상 위 상자는 여러 사진에서 찾았으나 하나의 ID로 연결하는 데 실패했다. 분홍 휴지통을 `bin`과 `cup`으로 따로 잡아 ID3과 ID8을 만들었다. 옆의 봉투는 ID10으로 구분됐으나 이름을 `bin`으로 잘못 붙였다. 12는 물리적 물체의 정확한 개수가 아니다. 마스크와 3D 점은 관측된 부분이며 개별 물체 전체 표면은 얻지 못했다.

같은 다섯 사진에 첫 장의 검토한 마스크만 넣어 [SAM 2.1 동영상 추적](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/sam2_video)을 실제 Windows CPU에서 실행했다. 노트북은 5장, 작은 상자와 책 두 권은 화면에 남아 있는 첫 3장에서 각각 ID를 유지했고 화면 밖으로 나간 뒤 마스크가 비었다. 분홍 휴지통은 한 ID로 유지됐고 마지막 사진에는 왼쪽에 남은 작은 부분만 마스크로 남았다. 추론 약 61.7초(다른 CPU 복원 동시 실행, 모델 로드 제외). 처음에 마스크 입력만 주면 시작 프레임을 추론하지 못하는 API 오류가 나서 시작 번호 0을 명시한 뒤 성공했다. 이것은 확인된 초기 마스크의 ID 유지 결과다. 재등장, 새 물체 자동 발견, 잘못된 초기 마스크의 자동 수정, 3D 전체 메시와 실제 축척은 미검증이다. `room16/seeded-tracking/tracking.jpg`와 마스크가 실제 산출물이다.

## 분할·형상 예측·API 선택

| 해야 하는 일 | 지금 적용하거나 비교할 방법 | 남은 검증 |
| --- | --- | --- |
| 종류 제안 | 기존 로컬 Grounding DINO. 이름은 바뀔 수 있는 후보로 저장 | 작은 상자·봉투·휴지통의 오탐과 누락을 동일 사진에서 비교 |
| 개별 물체와 위치 | SAM 2.1 마스크/동영상 추적과 다중 시점 RGB 특징. 가려짐은 보류하고 다른 방향에서 다시 관측 | 서로 다른 같은 종류 물체의 ID, 중복/전환/누락 수. 안정된 메시가 들어오면 가시 표면에 마스크 근거를 전달 |
| 가려진 물체의 3D 형상 추정 | [Meta SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects)는 사진+마스크로 물체 모델을 생성. [공식 실행 환경](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md)은 Linux와 NVIDIA VRAM 32GB를 명시. [fal 호스팅 API](https://fal.ai/models/fal-ai/sam-3/3d-objects/api)는 물체별 GLB와 pose/scale 메타데이터를 제공 | 추정 형상은 추가 시점에서 외곽·크기·기존 표면과의 충돌을 검증한다. 가려진 면의 레이블은 추정으로 유지. 물체 하나의 품질이 통과해야 방 전체의 후보 확대를 검토 |
| 마스크/이름의 대안과 LLM | [SAM 3](https://github.com/facebookresearch/sam3)는 같은 텍스트 개념에 해당하는 개별 마스크와 추적을 지원하며 공식 로컬 설치는 CUDA 요구. [Gemini 이미지 API](https://ai.google.dev/gemini-api/docs/image-understanding#segmentation)는 이름·2D 박스·마스크 응답을 지원. [OpenMask3D](https://github.com/OpenMask3D/openmask3d)는 여러 시점의 특징을 3D 인스턴스에 결합하는 참고 구현 | 이 컴퓨터의 SAM 3, Gemini, SAM 3D API는 아직 호출하지 않았다. LLM이 방의 축척이나 보이지 않은 표면을 검증해 주지는 않는다. API는 동일한 테스트 이미지에서 로컬 모듈보다 유리한지 확인할 때 평가하며 호출 비용과 데이터 제공 범위를 별도로 확인한다. |

고해상도 촬영의 원본 테스트가 필요해 삼성 기본 카메라로 가로 UHD 30fps 영상 한 개를 요청했다. 같은 구역을 느리게 옆으로 이동하고 책상 아래 바닥과 옆 물체를 함께 담는다. 저장 위치는 `.local-output/room-hd-input`이다. `prepare_room_video.py --check-overlap`은 1초마다 가장 선명한 표본을 원래 해상도로 보존하고 3개 구간을 평가용으로 뺀다. 필요한 곳은 공통 특징을 확인한 중간 장면을 추가한다. 합성 MP4 디코딩과 실제 저장 JPEG의 중간 시점 검증은 완료했다. 실제 S25 FE 영상 수집·디코딩과 고해상도 방 품질은 검증 대기다. [저장 사진의 입력 선택과 바닥 비교](capture-cadence-voxel-review.md#후속-고정-대조).

실제 방 기준은 세 방향 단색 외형, 실제 열린 통로와 바닥, 같은 종류 물체 각각의 일관된 ID, 확인 가능한 크기다. 고해상도 자료에서도 이 조건이 미달하면 빈 바닥을 임의의 메시로 메우기 전에 촬영/밀집 관측이 확보된 부분과 가능한 모델 추정 범위를 다시 판단한다. 게임 충돌 연결에는 이 검증을 통과한 지형이 필요하다.

## 재현

공식 샘플과 고정 OpenMVS 릴리스를 `.local-output/photo-mvs-reference`에 준비한다. 기존 환경의 pycolmap 4.2.1·psutil·OpenCV/Pillow와 별도 Open3D 0.19 환경을 사용했다.

```powershell
.local-output/da3-env/Scripts/python.exe -m tools.reconstruction.photo_mvs_sfm .local-output/photo-mvs-reference/sample/images .local-output/photo-mvs-reference/sceaux
.local-output/da3-env/Scripts/python.exe -m tools.reconstruction.photo_mvs_dense .local-output/photo-mvs-reference/sceaux .local-output/photo-mvs-reference/openmvs/vc17/x64/Release
.local-output/da3-env/Scripts/python.exe -m tools.experiments.photo_mvs_review .local-output/photo-mvs-reference/sceaux --images .local-output/photo-mvs-reference/sample/images
.local-output/mesh-reference-env/Scripts/python.exe -m tools.experiments.photo_mvs_review .local-output/photo-mvs-reference/sceaux
```

재실행할 때는 새 출력 경로를 사용한다. 작은 기존 방 JPEG는 밀집 단계에 `--native-resolution`을 사용한다. 라이선스와 담당 기능은 [도구 출처](../references/fusion-sources.md)에 기록했다.
