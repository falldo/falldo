"""Copy completed debug-app captures over ADB. No third-party Python dependencies."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "com.google.ar.core.examples.java.helloar"
CAPTURE_ID = re.compile(r"\d{8}T\d{6}_\d{3}Z_[a-f0-9]{8}\Z")


def find_adb():
    candidates = [shutil.which("adb")]
    for name in ("ANDROID_SDK_ROOT", "ANDROID_HOME"):
        if os.environ.get(name):
            candidates.append(str(Path(os.environ[name]) / "platform-tools/adb.exe"))
    properties = ROOT / "android-capture/local.properties"
    if properties.exists():
        for line in properties.read_text(encoding="utf-8").splitlines():
            if line.startswith("sdk.dir="):
                sdk = line.split("=", 1)[1].replace("\\:", ":").replace("\\\\", "\\")
                candidates.append(str(Path(sdk) / "platform-tools/adb.exe"))
    candidates.append(r"C:\Android\Sdk\platform-tools\adb.exe")
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise RuntimeError("ADB를 찾지 못했습니다. SDK 설치와 local.properties를 확인하세요.")


def main():
    parser = argparse.ArgumentParser(description="휴대폰의 한 장면 점군을 PC로 가져옵니다.")
    parser.add_argument("--all", action="store_true", help="모든 완료 캡처 가져오기 (기본: 최신 하나)")
    parser.add_argument("--serial", help="ADB 기기 ID (여러 기기 연결 시 지정)")
    args = parser.parse_args()
    adb = [find_adb()]
    devices = subprocess.run(adb + ["devices"], capture_output=True, check=True).stdout.decode()
    connected = [line.split()[0] for line in devices.splitlines()[1:]
                 if len(line.split()) >= 2 and line.split()[1] == "device"]
    if args.serial:
        if args.serial not in connected:
            raise RuntimeError("지정한 기기가 연결 또는 인증되지 않았습니다.")
        serial = args.serial
    elif len(connected) == 1:
        serial = connected[0]
    else:
        raise RuntimeError("인증된 USB 기기 하나를 연결하거나 --serial로 기기를 지정하세요.")
    adb += ["-s", serial]

    def run(*parts):
        result = subprocess.run(adb + list(parts), capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip()
                               or result.stdout.decode("utf-8", errors="replace").strip())
        return result.stdout

    try:
        ids = run("shell", "run-as", PACKAGE, "ls", "files/captures").decode().split()
    except RuntimeError as error:
        raise RuntimeError("아직 캡처가 없거나 디버그 앱이 아닙니다. 앱에서 ‘한 장면 캡처’를 먼저 누르세요.") from error
    completed = []
    for capture_id in sorted(ids, reverse=True):
        if not CAPTURE_ID.fullmatch(capture_id):
            continue
        base = f"files/captures/{capture_id}/"
        try:
            metadata_bytes = run("exec-out", "run-as", PACKAGE, "cat", base + "metadata.json")
        except RuntimeError:
            continue  # metadata is written last; incomplete captures are skipped.
        metadata = json.loads(metadata_bytes)
        if metadata.get("projection_intrinsics") != "camera_texture":
            print(f"이전 보정 방식 캡처 제외: {capture_id} (업데이트한 앱으로 다시 캡처하세요)")
            continue
        if metadata.get("capture_id") != capture_id or metadata.get("units") != "meters":
            raise RuntimeError("캡처 메타데이터 형식이 올바르지 않습니다.")
        cloud = run("exec-out", "run-as", PACKAGE, "cat", base + "cloud.ply")
        depth = run("exec-out", "run-as", PACKAGE, "cat", base + "depth_mm.bin")
        if not cloud.startswith(b"ply\n") or len(depth) != metadata["depth_width"] * metadata["depth_height"] * 2:
            raise RuntimeError("캡처 파일이 불완전합니다. 다시 촬영해 주세요.")
        payloads = [("cloud.ply", cloud), ("depth_mm.bin", depth)]
        if metadata.get("schema_version", 1) >= 2:
            pixels = metadata["depth_width"] * metadata["depth_height"]
            for name in ("raw_cloud.ply", "filtered_cloud.ply", "raw_depth_mm.bin", "confidence.bin"):
                content = run("exec-out", "run-as", PACKAGE, "cat", base + name)
                if (name.endswith(".ply") and not content.startswith(b"ply\n")
                    or name == "raw_depth_mm.bin" and len(content) != pixels * 2
                    or name == "confidence.bin" and len(content) != pixels):
                    raise RuntimeError("Raw·신뢰도 비교 파일이 불완전합니다.")
                payloads.append((name, content))
        if metadata.get("schema_version", 1) >= 3:
            for name in ("camera_rgb.png", "reference_rgb.png", "depth_rgb.bin"):
                content = run("exec-out", "run-as", PACKAGE, "cat", base + name)
                if (name.endswith(".png") and not content.startswith(b"\x89PNG\r\n\x1a\n")
                    or name == "depth_rgb.bin" and len(content) != pixels * 3):
                    raise RuntimeError("원본 사진·색 대응 파일이 불완전합니다.")
                payloads.append((name, content))
        payloads.append(("metadata.json", metadata_bytes))
        target = ROOT / "captures" / capture_id
        target.mkdir(parents=True, exist_ok=True)
        for name, content in payloads:
            temporary = target / (name + ".part")
            temporary.write_bytes(content)
            temporary.replace(target / name)
        completed.append(capture_id)
        print(f"가져옴: {capture_id} / {metadata['point_count']:,}점 / {target}")
        if not args.all:
            break
    if not completed:
        raise RuntimeError("완료된 캡처가 없습니다. 앱의 ‘저장 완료’ 문구를 확인하세요.")
    print("뷰어 실행: python pc-viewer/serve.py")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"오류: {error}", file=sys.stderr)
        sys.exit(1)
