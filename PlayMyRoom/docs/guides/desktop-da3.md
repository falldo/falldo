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

스캔 종료 후 session.json이 들어 있는 폴더를 저장소 downloads 안의 RoomScan.exe에 끌어다 놓으세요. PC가 사진 전체로 깊이를 계산하고 휴대폰 깊이에 맞춘 뒤 3D 뷰어를 엽니다. 결과는 스캔 폴더 안 da3-result에 저장됩니다. 실행 파일을 다른 위치에 두었다면 다음처럼 경로를 지정합니다.

```powershell
.\downloads\RoomScan.exe --project . "C:\스캔폴더\세션ID"
```
