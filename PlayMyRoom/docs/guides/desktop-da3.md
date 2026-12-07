# 저장한 방을 DA3로 복원하기

Windows PC에서 Git과 Python 3.12를 설치하고 이 저장소의 PlayMyRoom 폴더에서 PowerShell을 여세요. 모델과 Python 환경은 최초 한 번만 준비합니다.

```powershell
py -3.12 -m venv .local-output/da3-env
.local-output/da3-env/Scripts/python -m pip install -r tools/requirements/requirements-da3-cpu.txt
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git .local-output/da3-source
git -C .local-output/da3-source checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
.local-output/da3-env/Scripts/hf download depth-anything/DA3-LARGE-1.1 --revision 0e109ae307c5982f319a67cf6f9f99ccdc0ec97c --include config.json model.safetensors --local-dir .local-output/da3-demo-level/large-1.1
py -3.12 -m venv .local-output/mesh-reference-env
.local-output/mesh-reference-env/Scripts/python -m pip install -r tools/requirements/requirements-mesh-reference.txt
```

RoomScan.exe를 열고 **DA3 모델 폴더**에서 위 설치를 마친 PlayMyRoom 소스 폴더를 선택합니다. 휴대폰에서 촬영을 종료한 뒤 PC에서 **3D 생성**을 누릅니다. 예전에 저장한 스캔이나 3D 복원을 다시 열 때는 **스캔·결과 열기**를 사용합니다.

복원이 끝나면 같은 창에 **DA3 복셀 보기**가 열립니다. 결과와 실행 기록은 해당 스캔 폴더의 `da3-result`와 `da3-run.log`에 저장됩니다.
