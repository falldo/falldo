"""Check RGB files and depth-to-image correspondence. Optional QA dependency: Pillow."""
import argparse
import json
import math
from pathlib import Path
from PIL import Image


def check(directory):
    m=json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
    assert m['schema_version']>=3 and m['rgb_pairing']=='same_arcore_frame'
    camera=Image.open(directory/'camera_rgb.png').convert('RGB')
    reference=Image.open(directory/'reference_rgb.png').convert('RGB')
    assert camera.size==(m['rgb_width'],m['rgb_height'])
    assert reference.size==(m['reference_rgb_width'],m['reference_rgb_height'])
    packed=(directory/'depth_rgb.bin').read_bytes()
    dw,dh=m['depth_width'],m['depth_height']
    assert len(packed)==dw*dh*3
    a,b,c,d,e,f=m['depth_to_image_affine']
    assert all(math.isfinite(v) for v in (a,b,c,d,e,f))
    def pixel(u,v):
        x,y=a*u+b*v+c,d*u+e*v+f
        assert -.01<=x<=camera.width and -.01<=y<=camera.height, 'Mapped pixel outside camera image'
        return camera.getpixel((max(0,min(camera.width-1,int(x))),max(0,min(camera.height-1,int(y)))))
    # Float32 operations on Android can round near integer boundaries. Allow neighbouring
    # source pixels only within 0.001 px, not arbitrary RGB differences.
    def possible(u,v):
        x,y=a*u+b*v+c,d*u+e*v+f
        return {camera.getpixel((max(0,min(camera.width-1,int(x+dx))),max(0,min(camera.height-1,int(y+dy)))))
                for dx in (-.001,0,.001) for dy in (-.001,0,.001)}
    for y in range(dh):
        for x in range(dw):
            pixel(x/dw,y/dh)
            i=(y*dw+x)*3
            assert tuple(packed[i:i+3]) in possible(x/dw,y/dh), f'Depth RGB mapping mismatch at {x},{y}'
    for y in range(reference.height):
        for x in range(reference.width):
            u,v=(x+.5)/reference.width,(y+.5)/reference.height
            pixel(u,v)
            assert reference.getpixel((x,y)) in possible(u,v), f'Reference crop mismatch at {x},{y}'
    delta=(int(m['rgb_timestamp_ns'])-int(m['android_camera_timestamp_ns']))/1e6
    print(f'PASS RGB: camera {camera.size}, reference {reference.size}, {dw*dh:,} depth RGB samples, affine mapping')
    print(f'CPU image vs Android camera timestamp: {delta:.3f} ms; visual alignment/scene quality still require inspection.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    check(parser.parse_args().directory)
