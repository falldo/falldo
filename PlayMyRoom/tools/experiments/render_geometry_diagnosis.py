"""Render diagnostic evidence from actual saved photos; not a reconstruction demo."""
import argparse
import io
import json
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pc-viewer'))
from live_scan import decode_packet


def render(root, output):
    report = json.loads((root / 'structure/rgb_geometry/report.json').read_bytes())
    probe = report['heldout_camera_probe']
    canvas = Image.new('RGB', (1240, 960), '#111d2a')
    draw = ImageDraw.Draw(canvas)
    font_path = 'C:/Windows/Fonts/malgun.ttf'
    def text(x, y, value, size=19, color='#e6edf5'):
        font = ImageFont.truetype(font_path, size) if Path(font_path).exists() else ImageFont.load_default()
        draw.text((x, y), value, font=font, fill=color)
    text(28, 20, '사진·깊이 충돌 진단 — 형상 보정 결과가 아닙니다', 28)
    text(28, 65, '기록된 자세로 RGB 위치 계산 → 다른 사진과 대조. 깊이·상자 치수는 위치 계산에 미사용.')
    held = report['held_out_sequence']
    *_, jpeg = decode_packet((root / f'{held:04d}.rsc').read_bytes())
    photo = Image.open(io.BytesIO(jpeg)).convert('RGB')
    canvas.paste(photo, (28, 125))
    text(28, 96, f'비교 사진 {held} · 검증 특징 위치', 19)
    for item in probe['validation_residuals']:
        x, y = item['observed_uv']
        x += 28
        y += 125
        draw.ellipse((x-4, y-4, x+4, y+4), outline='#5ad7d1', width=2)
    text(710, 100, '카메라 자세 조정 전후 · 별도 검증 특징 16개', 19)
    text(710, 131, '주황: 원래 자세   초록: 다른 특징으로 조정한 자세', 16)
    left, top, width = 750, 180, 410
    maximum = 5.
    for tick in range(6):
        x = left + tick / maximum * width
        draw.line((x, top-12, x, top+290), fill='#30475b')
        text(x-5, top-35, str(tick), 14)
    text(1170, 145, 'px', 14)
    for index, item in enumerate(probe['validation_residuals']):
        y = top + index * 18
        text(710, y-5, str(index+1), 12)
        draw.rectangle((left, y, left+min(maximum, item['before_px'])/maximum*width, y+5), fill='#edb168')
        draw.rectangle((left, y+7, left+min(maximum, item['after_px'])/maximum*width, y+12), fill='#76d2a2')
    text(28, 505, f"검증 위치 차이 중앙값 {probe['before_validation_median_px']:.2f} → {probe['after_validation_median_px']:.2f}px", 24)
    text(28, 545, '깊이/실물 정확도의 정답은 아님. 상자 내부에서 검증한 RGB 특징은 0개.', 20, '#f2cc8c')
    text(28, 589, '연속 저장 사진의 변화: 상자가 일부 잘린 장면 포함', 20)
    for column, seq in enumerate([7, 8, 9]):
        *_, jpeg = decode_packet((root / f'{seq:04d}.rsc').read_bytes())
        tile = Image.open(io.BytesIO(jpeg)).convert('RGB').resize((380, 214))
        x = 28 + column * 402
        canvas.paste(tile, (x, 645))
        text(x, 615, f'장면 {seq}', 18)
    interval = report['capture_intervals']
    text(28, 881, f"실제 저장 간격 중앙값 {interval['median_ms']/1000:.2f}초 · 연속 추적은 검증 기준에서 실패", 19)
    text(28, 918, '조정은 진단용으로만 계산. 원래 지도·카메라 자세·기각된 형상은 변경하지 않았습니다.', 17, '#b6c6d5')
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(output.resolve())


def render_region_depth(root, output):
    folder = root / 'structure/rgb_geometry'
    report = json.loads((folder / 'report.json').read_bytes())
    region = json.loads((folder / 'box_depth_diagnosis.json').read_bytes())
    if region['status'] != 'sparse_region_depth_compared':
        raise ValueError('Insufficient validated region features for this figure')
    canvas = Image.new('RGB', (1240, 700), '#111d2a')
    draw = ImageDraw.Draw(canvas)
    def text(x, y, value, size=20, color='#e6edf5'):
        font = ImageFont.truetype('C:/Windows/Fonts/malgun.ttf', size)
        draw.text((x, y), value, font=font, fill=color)
    text(28, 22, '상자 일부 표면: 사진 기하와 입력 깊이가 다릅니다', 28)
    text(28, 68, '사진 위치 계산에 깊이·직육면체·사용자 치수를 넣지 않았습니다. 실제 자세/전체 형상 정확도는 미검증.', 18)
    held = report['held_out_sequence']
    *_, jpeg = decode_packet((root / f'{held:04d}.rsc').read_bytes())
    canvas.paste(Image.open(io.BytesIO(jpeg)).convert('RGB'), (28, 140))
    text(28, 108, f"위치 계산에서 제외한 사진 {held} · 같은 표면의 검증점 {region['unique_box_tracks']}개", 19)
    for index, point in enumerate(region['point_results']):
        observation = next(o for o in point['observations'] if o['sequence'] == held)
        x, y = observation['uv']
        x += 28
        y += 140
        draw.ellipse((x-5, y-5, x+5, y+5), outline='#5ad7d1', width=2)
        text(x+7, y-7, str(index+1), 13, '#5ad7d1')
    text(722, 108, '책상 위 높이 · 특징점별 비교', 22)
    text(722, 142, '청록: RGB 기하   주황: 같은 위치의 Full', 17)
    left, top, width, height = 764, 195, 400, 285
    def py(cm):
        return top + height * (8-cm)/9
    for cm in range(-1, 9):
        y = py(cm)
        draw.line((left-10, y, left+width, y), fill='#4b6477' if cm == 0 else '#263c50', width=2 if cm == 0 else 1)
        text(left-40, y-10, str(cm), 16)
    text(left-43, top-28, 'cm', 16)
    for index, point in enumerate(region['point_results']):
        x = left + 30 + index * 53
        for offset, value, color in [(-9, point['rgb_height_cm'], '#5ad7d1'),
                                      (9, point['full_height_median_cm'], '#edb168')]:
            y = py(value)
            draw.line((x+offset, py(0), x+offset, y), fill=color, width=7)
            draw.ellipse((x+offset-5, y-5, x+offset+5, y+5), fill=color)
        text(x-4, top+height+8, str(index+1), 16)
    text(28, 538, f"사진으로 구한 표면 높이 중앙값 {region['box_height_above_rgb_desk_median_cm']:.2f}cm", 25, '#5ad7d1')
    text(28, 580, f"같은 위치 Full 관측 {region['full_comparisons']}개의 높이 중앙값 {region['same_features_full_height_median_cm']:.2f}cm", 25, '#edb168')
    text(28, 632, '일부 점의 진단입니다. 완성된 상자 모델·숨은 면·전체 방 복원을 뜻하지 않습니다.', 19)
    text(28, 663, f"RGB 위치는 기록된 ARCore 자세에 의존합니다. Raw 비교는 높은 신뢰도 표본 {region['high_confidence_raw_comparisons']}개뿐입니다.", 17, '#b6c6d5')
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(output.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / '.local-output/geometry-diagnosis-review.png')
    parser.add_argument('--region-depth', action='store_true')
    args = parser.parse_args()
    (render_region_depth if args.region_depth else render)(args.directory, args.output)
