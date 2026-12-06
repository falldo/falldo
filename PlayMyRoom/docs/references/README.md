# 참고자료 및 제3자 출처

## 포함한 외부 소스

| 출처 | 사용 범위와 라이선스 |
| --- | --- |
| [Google ARCore Android SDK](https://github.com/google-ar/arcore-android-sdk) | HelloAR Java 샘플의 카메라·렌더링 기반을 사용. 원본 표시, 변경 범위 및 SDK 이용 조건은 [UPSTREAM.md](../../android-capture/UPSTREAM.md)와 [원본 LICENSE](../../android-capture/LICENSE)에 기록. |
| [Three.js r187](https://github.com/mrdoob/three.js/releases/tag/r187) | 브라우저 3D 렌더러, 카메라 조작, PLY 로더. MIT 라이선스와 저작권 표시 보존. [포함한 파일 목록](../../pc-viewer/THIRD_PARTY.md) · [원본 LICENSE](../../pc-viewer/vendor/three/LICENSE) |

## 별도로 설치해 사용한 도구와 데이터

- **Depth Anything 3**로 사진 깊이를 추정했다. 실험에 사용한 Large 1.1은 GitHub 모델 표와 Hugging Face 모델 카드의 라이선스 표기가 다르다. 가중치는 별도 배포본에 있으며 프로젝트 라이선스의 적용 범위와 구분한다. [공식 저장소 모델 표](https://github.com/ByteDance-Seed/Depth-Anything-3#-model-cards) · [사용한 체크포인트의 모델 카드](https://huggingface.co/depth-anything/DA3-LARGE-1.1/blob/0e109ae307c5982f319a67cf6f9f99ccdc0ec97c/README.md) · [DA3 검토 기록](depth-anything-3-review.md)
- **Open3D**의 표면 통합을 사용했고 **COLMAP·OpenMVS**를 비교 실험했다. [융합·비교 도구의 사용 범위](fusion-sources.md)
- **SAM 2.1**, **Grounding DINO**, **TripoSR** 등은 물체 영역·이름·가려진 형태의 실험에 사용했다. [모델과 의존성 목록](model-sources.md)
- 공식 **DA3 예시**와 **ScanNet++**을 사용해 책상·실내 장면을 비교했다. 배포 데이터의 이용 조건은 각 출처에서 확인할 수 있다. [DA3 예시](https://depth-anything-3.github.io/) · [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/) · [사용 데이터와 검증 기록](../history/da3-room-quality-review.md)
- 다른 공간 복원 프로젝트와 연구는 설계 조사 자료로 기록했다. [관련 프로젝트 목록](related-room-scanning-projects.md)

