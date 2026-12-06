# 근거를 확인한 DA3 메시 복원 계획

**현재 실행 계획이 아님 — 2026-11-26 후속 기각.** 이 계획에 따른 공식TSDF/연결·기하 검증을 실행했지만 사용자가 큰 형상 미달과 반복 조정을 다시 지적했다. 아래는 조사/실행 이력으로 보존한다. 현재는 [복원 전략 재검토](reconstruction-strategy-reset.md)와 [개발 계획](development-plan.md)을 따른다. 아래의 ‘다음 실행 단위’를 그대로 재개하지 않는다.

작성: 2026-11-26. 목적은 물체의 큰 외형·크기·위치와 통로가 유지되는 게임용 표면이다. 사용자는 임의의 가공법을 고르지 말고 실제 사례와 DA3 구조·이론을 조사한 뒤 계획을 세워 진행하도록 지시했다. 기존 품질 기각/TSDF 실패를 작업 전에 읽었다. 이 문서는 새 가공 실행 **전에** 작성했다.

## 1. 조사 결론과 정정

DA3의 기본 GLB 내보내기는 사진색 점군이지만, **공식 저장소의 벤치마크에는 TSDF 통합→삼각형 메시 추출이 이미 구현되어 있다.** 이전 설명은 기본 exporter와 저장소 전체 기능을 충분히 구분하지 못했다. 메시 추출을 독자적으로 발명하거나 점을 임의로 연결할 필요가 없다. 다만 이 알고리즘도 잘못된 자세·깊이·미관측을 자동으로 해결하지 않는다.

공식 코드가 존재한다는 것은 깨끗한 우리 방 결과의 보장이 아니다. 이전에 이미 ARCore 입력/자체 가중 TSDF를 실행했고 사용자가 기각했다. 이번 계획의 차이는 공식 참조 함수 재현·단위/좌표 검증·입력 일관성 선행 조건·대조군을 고정하는 것이다. 같은 불량 입력에 새 후처리만 붙이는 반복을 하지 않는다.

## 2. 실제 사례와 확인 수준

| 사례·1차 출처 | 실제 구현/공개 결과 | 우리에게 유용한 점·한계 |
| --- | --- | --- |
| [DA3 공식 벤치마크](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/docs/BENCHMARK.md), [실제 함수](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/src/depth_anything_3/bench/utils.py) | `create_tsdf_volume`, `fuse_depth_to_tsdf`에서 Open3D ScalableTSDFVolume로 깊이/RGB/K/외부 자세를 넣어 `extract_triangle_mesh` 호출. 평가 시 그 메시에서 다시 점을 샘플링 | DA3 출력에서 표면으로 가는 가장 직접적인 공식 기준. benchmark의 GT 자세 정합/마스크는 우리에게 없으므로 복사하지 않는다. |
| [Open3D RGBD integration](https://www.open3d.org/docs/release/tutorial/pipelines/rgbd_integration.html) | 공개 RGB-D/카메라 궤적을 통합해 실내 삼각형 메시를 보여주는 실행 튜토리얼. TSDF→Marching Cubes | 우리 PC에 이미 설치한 CPU Open3D로 참조 기능을 검증할 수 있다. 입력 자세/깊이 품질이 전제다. |
| [OpenMVS 실제 단계별 결과](https://github.com/cdcseacave/openMVS/wiki/Usage), [메시 코드](https://github.com/cdcseacave/openMVS/blob/master/libs/MVS/SceneReconstruct.cpp) | dense cloud→Delaunay/가시성 graph cut 표면→사진에 따른 refine→texture. 공식 페이지에 rough/refined/textured mesh 사례 | 점군을 화면에서 두껍게 표시한 것이 아닌 실제 메시 사례. 보정된 카메라/일치 관측이 필요하며 현재 파이프라인으로 즉시 교체하지 않는다. 코드 AGPLv3 계열. |
| [2D Gaussian Splatting, SIGGRAPH2024](https://github.com/hbb1/2d-gaussian-splatting), [mesh_utils](https://github.com/hbb1/2d-gaussian-splatting/blob/main/utils/mesh_utils.py) | 학습된 표면 지향 Gaussian의 깊이/법선을 렌더한 뒤 bounded/unbounded TSDF로 메시 추출. 공개 결과와 추출 명령 제공 | Gaussian 렌더와 실제 메시가 별도 단계임을 확인. 장면별 최적화·CUDA 기반 코드/비상업 연구 라이선스라 현 CPU/기간의 우선 경로로 선택하지 않는다. |
| [PoissonRecon 원저자 구현](https://www.cs.jhu.edu/~misha/Code/PoissonRecon/Version18.74/) | 일관되게 방향을 붙인 법선이 있는 점들에서 Poisson 계열 방정식을 풀어 삼각형 표면 추출 | 실제 매끄러운 표면 방법이다. 법선 오류·중복 표면·열린 방/미관측을 덮는 문제 때문에 현재 뒤틀린 점군의 첫 보정법으로 채택하지 않는다. |
| [DA3 커뮤니티 Florent Poux 예제](https://github.com/florentPoux/3d-reconstruction-depth-anything), [실제 코드](https://github.com/florentPoux/3d-reconstruction-depth-anything/blob/main/da_3d_reconstruction.py) | `create_voxel_cube_mesh`는 각 점유 복셀에 큐브8정점/12삼각형을 생성한다 | 메시 파일은 맞지만 연속된 실제 표면을 추정한 사례와 다르다. 깔끔한 방 복원의 증거로 인용하지 않는다. |

위 외부 프로젝트들을 우리 PC에서 모두 실행/품질 검증한 것은 아니다. 논문·공식 출력 예시와 구현을 확인한 조사이며, 실제 로컬 검증 결과는 아래 작업 기록에 별도 추가한다. ComfyUI의 단일 사진 mesh/Reddit 수동 Poisson 가이드는 다중 시점 방 복원의 검증된 사례와 혼용하지 않는다.

## 3. DA3가 공간을 표현하는 방식

[DA3 논문 §3.1/3.2](https://arxiv.org/html/2511.10647v1#S3)는 여러 사진의 patch token 사이 attention으로 관계를 계산하고 깊이와 광선을 예측한다. 광선은 출발점과 방향의6성분이며 방향은 단위 길이로 정규화하지 않는다. 논문의 camera-to-world 표기로 `P = t + D(u,v) R K⁻¹ [u,v,1]ᵀ`다. 따라서 D는 광선 길이를 무조건 곱하는 Euclidean range로 취급하면 안 된다.

실제 API 기본값은 별도의 빠른 camera head에서 K/자세를 얻고 ray 출력을 버린다. `use_ray_pose=True`는 ray로 카메라를 얻는 다른 경로다. [공식 API](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/src/depth_anything_3/api.py), 로컬 `model/da3.py`를 대조했다. 어느 쪽이 우리 자료에서 좋은지는 대조 없이 확정하지 않는다.

저장 `Prediction`의 깊이/신뢰도는 N×H×W, K는 N×3×3, 외부 자세는 OpenCV world-to-camera N×3×4다. 우리 저장본에서 이 shape를 실제 확인했다. 이 배열에는 삼각형 연결/체적/충돌 구조가 없다. w2c `[R|t]`를 사용할 때는 `P_world=Rᵀ(D K⁻¹p−t)`다. RGB·깊이와 같은 크기의 K, 같은 픽셀 중심·crop, 같은 좌표계/단위를 유지해야 한다.

공식 기능은 세 경로로 구분한다.

1. `GLB`: 깊이/K/자세→역투영→신뢰도 점 제외→사진색 점군/카메라 표시. 확장자가 GLB여도 삼각형 메시라는 뜻은 아니다.
2. `benchmark`: 깊이/RGB/K/자세→TSDF→triangle mesh→평가용 점 샘플링. 이 단계가 표면 복원이다.
3. 선택적 `3DGS`: 위치·scale·회전·불투명도·색상계수를 갖는 Gaussian으로 새 시점 렌더. 삼각형 메시와 같지 않으며 Small에는 해당 헤드가 없다.

주의: HiRoom 등의 benchmark 준비는 GT 자세로 축척/좌표를 정합하고 일부 데이터셋 GT 유효 마스크를 쓴다. posed mode는 GT K/자세를 반환하는 코드도 있다. 이는 평가 조건이지 우리 방에서 자동으로 얻는 정보가 아니다. mesh sampling 실패 시 난수 점을 내는 fallback도 있어 그 함수는 가져오지 않는다. 실패는 실패로 기록한다. 논문/코드에 있는 모든 dataset-specific 처리를 일반 스캐너 구현으로 복사하지 않는다.

## 4. 선택한 표면 방법의 이론과 적용 조건

[Curless & Levoy1996](https://www.graphics.stanford.edu/papers/volrange/)의 정합된 거리 영상에 대한 가중 signed-distance 통합을 바탕으로 한다. 관측 깊이와 복셀의 카메라 Z 차이를 절단 거리 μ로 제한해 누적하고, 여러 관측의 가중 평균장 F의0등위면을 Marching Cubes로 추출한다. [Open3D 참조](https://www.open3d.org/docs/release/tutorial/pipelines/rgbd_integration.html).

`F_new=(W_old F_old+w f_i)/(W_old+w)`. 같은 표면 주변의 무작위 잡음을 줄이는 원리이며, 카메라 자세 최적화나 체계적 깊이 편향 교정은 아니다. 틀린 표면을 평균하면 물체가 두꺼워지거나 사이 공간이 메워진다. 복셀 크기는 표현 해상도이지 실측 정확도 보증이 아니다. 관측하지 않은 공간을 전부 빈 공간/통과 가능으로 바꾸지 않는다.

첫 기준은 공식 `create_tsdf_volume`/`fuse_depth_to_tsdf`를 그대로 사용한다. 기하를 바꾸지 않는 source AST 함수 선택으로 필요한 두 함수만 실행할 수 있으며 공식 원본/함수 AST 해시를 기록한다. 전체 benchmark를 실행한 것으로 표현하지 않는다. 공식7Scenes 값 `voxel=4/512 m`, `sdf_trunc=.04m`는 **미터가 알려진 합성 제어군의 출처 있는 기준값**으로만 쓴다. 우리 상대 깊이에 이 숫자를 미터처럼 넣지 않는다. 우리 자료의 값은 축척·관측 잔차·캐릭터 통로 여유를 확보한 후 계획에 기록하며, 조정으로 실패를 숨기지 않는다.

Poisson은 법선장과 잘 맞는 암시적 표면을 풀어 매끄럽게 만들지만 현재 열린 장면에서 빈 곳을 메우는 추정이 개입한다. ball pivoting/단순 영상 격자 연결 역시 정합/누락을 해결하는 기능이 아니다. 현재는 TSDF 공식 기준을 우선하고 새로운 방법들을 동시에 설치/시도하지 않는다.

## 5. 실행 순서와 통과/중단 기준

| 단계 | 할 일 | 확인 결과/중단 조건 |
| --- | --- | --- |
| P0 참조 경로 | 공식 함수로 미터/카메라가 알려진 작은 합성 평면을 통합, 공식 동봉 SOH 두 장을 같은 Small로 추론해 데이터 형태/원본 출력 확인 | 평면의 알려진 위치·단위가 맞고 좌표/카메라 재투영이 일치해야 함. SOH는 GT가 없어 실행 비교일 뿐 물리 정확도 통과가 아님. 기존 방 데이터/지도 변경 없음. |
| P1 입력 대응 | 원본59장에서 시간만으로 자르지 않고 인접·재방문 대응 그래프/선명도/공간 분포를 검토. 연결된 작은 구역과 보류 사진을 먼저 고정 | SIFT만으로 DA3 실패를 확정하지 않는다. 대응이 부족하면 그 구간을 병합하지 않고 분리/미확인으로 둔다. 현재16장 실패 상태를 숨기지 않는다. |
| P2 좌표·깊이 일관성 | 같은 사진으로 DA3 자체 자세/ARCore 조건부를 대조, 보류 RGB 재투영/시점 간 깊이 일관성과 가림을 확인 | 체계적 오차/불안정 자세가 남으면 표면 가공으로 넘어가지 않음. confidence는 오차 mm나 실제 확률이 아니다. 낮은 신뢰도 전체40% 제거의 면적 손실도 함께 기록. |
| P3 기준 메시 | 통과한 한 구역의 원본 깊이·K·자세를 공식 TSDF 함수에 입력. 직접 점군 출력과 같은 입력의 기준 메시 비교 | 원본/보정/미관측 구분, 단색·단면·다른 시점에서 겹침·큰 부피·경계/틈이 유지돼야 함. 점/삼각형 수와 매끈함은 통과 근거 아님. 이전 자체 TSDF를 새 성공으로 재사용하지 않음. |
| P4 검증 후 정리 | 검증된 표면에 한해 고립 성분/간소화·색상·충돌 구조 처리 | 간소화 전후 원본 관측/큰 장애물·좁은 간격/이동 가능 여부 비교. 보지 못한 면을 채운 경우 추정으로 표시. P3 실패면 중단. |
| P5 작은 게임 구역 | 사용자 확인을 받은 큰 형상/통로에서 캐릭터 이동·목표 하나 연결 | 실제 지지/충돌 확인. 품질 기각 상태에서 전체 방·여러 게임 모드로 범위 확대하지 않음. |

학습 모델 추론·데이터셋 평가·GPU학습·표면 통합을 구분한다. 현 CPU 환경에서 무료로 가능한 P0~P3부터 진행한다. 새 GPU/유료 서비스/대규모 모델 설치를 전제로 하지 않는다. 검증 임계값은 공식 제어군/픽셀 오차·측정 잔차에서 근거를 기록한 후 확정하며, 현재 없는 실측 정답으로 F1/Chamfer 정확도를 꾸미지 않는다.

## 6. 이번 실행 기록

계획 작성 시점에는 P0 실행 전이다. 실행 후 실제 결과·한계와 다음 판단을 추가한다. 현재 넓은59장 자료는 품질 기각 상태이며 바로 새 메시를 만들어 채택하지 않는다.

### P0 후 한정 대조 선언

공식 TSDF 함수의 합성 평면/미관측 구멍 제어는 별도 Open3D0.19 환경에서 통과했다. 다음 대조는 넓은59장이 아니라 **이미 RGB 참조/보류 시점 대조를 수행한 작은 상자4장**(`dc2139749b474e0cba266031deb06879`의6/13/20/30)으로 제한한다. 기존 병용 NPZ의 원래 깊이/RGB/K/자세를 공식 함수에 그대로 넣고, 기존 동일4장 격자 메시와 동일 보류37번 시점에서 비교한다. 상자 실측 치수/보류 사진은 메시 생성에 넣지 않는다. 공식7Scenes 기준 voxel7.8125mm/trunc4cm를 미리 고정한 **참조 대조**이며 우리 입력의 최적값으로 주장하지 않는다. confidence 필터·정합·평활화·도형 피팅·구멍 채우기·삼각형 후선별을 새로 추가하지 않는다. 영역/경계/면적이 악화되면 그대로 기각하며 파라미터를 바꿔 통과시키지 않는다. 작은 영역의 결과를 넓은 구역 복원으로 일반화하지 않는다.

첫 국소 비교의 기존 격자는160×90, 공식 TSDF 입력은504×280이므로 알고리즘 효과에 해상도 차이가 섞인다. 첫 결과/그림은 별도 보존하고 **504×280 깊이를 그대로 연결한 격자 대조군**을 추가해 같은 원래 해상도에서도 비교한다. TSDF의 설정/메시는 바꾸지 않는다.

### 실제 실행 결과

- `run_da3_reference.py`: 고정 공식 소스에 동봉된 SOH 사진2장을 같은 Small CPU로 추론했다. 504×280, 전처리 포함3.68초. 배열/공식 GLB 저장·재읽기 통과. `.local-output/mesh-reference-control/soh-small/`에 원본 해시/NPZ/GLB/보고서를 보존했다. GT가 없으므로 공식 웹 예시의 동등 품질/물리 정확도/깨끗한 방 복원으로 판정하지 않는다.
- `check_official_da3_tsdf.py`: 공식 함수2개를 알고리즘 변경 없이 선택 실행했다. 회전/이동한 카메라3대에서 Z=1m 평면과 같은 평면의 관측하지 않은 중앙 구멍을 제어군으로 사용했다. 기존 Python3.14/Open3D0.20/NumPy2.4 환경에서는 빈 메시가 나왔다. 동일 소스·입력은 별도 Python3.12/Open3D0.19/NumPy1.26 환경에서 통과했다. 이 환경은 공식 PyPI 패키지로 별도 생성했고 기존 환경/모델/앱은 변경하지 않았다. 실제 버전은 `tools/requirements/requirements-mesh-reference.txt`다.
- Open3D의 [이슈7592](https://github.com/isl-org/Open3D/issues/7592)는 metric float32의 TSDF 활성화에서 다시1000으로 나눠지는 증상을 보고한다. 로컬 API probe도2m float depth를 scale1000으로 역투영할 때0.20은0.002m,0.19는2m를 반환했다. 환경 비교에는 Python/NumPy 차이도 있으므로 버전만의 완전한 통제라고 쓰지 않지만 소스/증상과 일치한다. Open3D0.20의 텐서 VoxelBlockGrid로 메시를 실제 생성했던 **과거 방의 요철 원인으로 소급하지 않는다**.
- 0.19 제어군의 평면 Z오차95백분위는0.307mm(합성 정답), 중앙 광선 깊이1.000051m. 중앙을 관측하지 않은 제어군은 광선 교차가 없어 구멍이 유지됐다. 이 수치는 완벽한 합성 입력의 함수/단위 검사이며 실제 휴대폰 정확도가 아니다. `tsdf-control-open3d-0.19.0.json`/`0.20.0.json`에 성공/실패를 분리했다.
- `compare_official_da3_mesh.py`: 이전 상자4장의 같은 DA3 병용 NPZ를 공식 TSDF 함수에 넣어 실제 삼각형 메시를 만들었다. voxel7.8125mm/trunc4cm 고정, 후처리 없음. 보류37번은 생성에서 제외했다. 파일 `box4/official-tsdf.ply`, 실제 같은 시점의 단색 그림 `box4/comparison.png`다. 참고로9,789정점/18,321면이며 이 개수는 품질 근거가 아니다.

| 보류 사진 진단 | 기존 격자160×90 | 원해상도 격자504×280 | 공식 TSDF |
| --- | ---: | ---: | ---: |
| 상자 영역 IoU | 89.98% | 88.93% | 91.44% |
| 경계 중앙값 | 2.00px | 2.83px | 3.00px |
| 경계95백분위 | 13.89px | 16.00px | 8.94px |
| Raw 표본 비교 면적 | 100% | 100% | 100% |

같은 원해상도에서도 큰 경계 오차/영역 일치는 개선됐지만 중앙 경계 오차는 악화됐다. 실제 표면은 여전히 둥글고 큰 삼각형의 면 표현과 작은 구멍이 있다. 이 후보를 전체 품질 통과/채택으로 판정하지 않는다. IoU는 검토된 SAM 마스크/같은 RGB 책상 기준의 제한된 투영 진단이지 실측 정답이 아니다. Raw차이는 약83.6→80.9mm로 여전히 크며 Raw도 독립 정답이 아니다. 상세 수치는 `box4/report.json`에 모두 보존했다. 초기 저해상도 비교는 `report-initial-lowres.json`/`comparison-initial-lowres.png`로 보존했다.

### 다음 실행 단위

이론·공식 구현에 따른 삼각형 표면 생성 경로와 기준 환경을 확보했다. 이제 **P1/P2: 넓은 원본의 공통 관측·시점/깊이 일관성**을 먼저 해결해야 한다. 현재59장 전체에 mesh 함수만 붙이는 것은 진행하지 않았다. 상자 국소 대조의 부분 개선으로 넓은 자료의 기존 품질 기각을 뒤집지 않는다.

재현 명령:

```powershell
.local-output/da3-env/Scripts/python.exe -m tools.experiments.run_da3_reference
.local-output/mesh-reference-env/Scripts/python.exe -m tools.experiments.check_official_da3_tsdf
.local-output/mesh-reference-env/Scripts/python.exe -m tools.experiments.compare_official_da3_mesh
```
