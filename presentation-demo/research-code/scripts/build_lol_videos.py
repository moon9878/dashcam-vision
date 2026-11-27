"""LOL-v2 Real 테스트 100쌍(PNG)을 무손실 FFV1 영상 두 개(입력/정답)로 묶는다.

프레임 i의 입력과 정답은 같은 장면의 저조도/정상조도 사진이므로 reference_alignment frame_offset=0이 정확하다.
무손실이라 PNG와 비트 단위로 같은지 다시 읽어 확인한다. 연속 프레임은 서로 다른 장면이다(시간적 연속성 없음).
사용: python scripts/build_lol_videos.py runtime/datasets/lolv2_real_test
"""
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

FPS = 10


def build(root):
    root = Path(root)
    for kind in ('Input', 'GT'):
        files = sorted(glob.glob(str(root / kind / '*.png')))
        if not files:
            raise SystemExit(f'{root / kind}에 PNG 없음')
        h, w = cv2.imread(files[0]).shape[:2]
        out = root / f'lolv2_real_test_{kind.lower()}.mkv'
        wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'FFV1'), FPS, (w, h))
        if not wr.isOpened():
            raise SystemExit('FFV1 writer를 열 수 없음')
        for f in files:
            img = cv2.imread(f)
            if img.shape[:2] != (h, w):
                raise SystemExit(f'{f}: 크기 불일치')
            wr.write(img)
        wr.release()
        cap = cv2.VideoCapture(str(out))
        for i, f in enumerate(files):
            ok, fr = cap.read()
            if not ok or not np.array_equal(fr, cv2.imread(f)):
                raise SystemExit(f'{out}: 프레임 {i} 무손실 확인 실패')
        print(f'{out}: {len(files)} frames {w}x{h} @ {FPS}fps, lossless OK')


if __name__ == '__main__':
    build(sys.argv[1] if len(sys.argv) > 1 else 'runtime/datasets/lolv2_real_test')
