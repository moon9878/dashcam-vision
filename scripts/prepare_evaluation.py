"""Extract 10 native-resolution frames per representative video for manual ground truth."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2

from dashcam_cv import paths
from scripts.batch_compare import DEFAULT_SAMPLES, sample_indices, file_hash
from dashcam_cv.evaluation import TARGET_CLASSES
from dashcam_cv.video import scan_timeline, iter_timed_frames


def prepare(samples, output, count=10):
    sources = [samples / name for name in DEFAULT_SAMPLES]
    if any(not p.is_file() for p in sources):
        raise ValueError("Representative source clips are missing")
    output.mkdir(parents=True, exist_ok=False)
    (output/'images').mkdir()
    images = []
    for source in sources:
        timeline = scan_timeline(source)
        wanted = set(sample_indices(timeline.frame_count, count))
        sha = file_hash(source)
        gen = iter_timed_frames(source, timeline)
        try:
            for index, ts, frame in gen:
                if index not in wanted:
                    continue
                ident = f'{source.stem}_{index:06d}'
                path = output/'images'/f'{ident}.png'
                ok, encoded = cv2.imencode('.png', frame)
                if not ok:
                    raise RuntimeError('PNG encoding failed')
                with path.open('xb') as f:
                    f.write(encoded.tobytes())
                images.append({'id': ident, 'image': f'images/{ident}.png',
                    'image_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'source_video': str(source.resolve()), 'source_sha256': sha,
                    'frame_index': index, 'timestamp_ms': ts,
                    'timestamps_reliable': timeline.timestamps_reliable,
                    'width': frame.shape[1], 'height': frame.shape[0],
                    'reviewed': False, 'boxes': []})
        finally:
            gen.close()
    payload = {'schema_version': 1, 'classes': TARGET_CLASSES,
        'note': 'Empty boxes are NOT negative labels until reviewed=true. Manually label every target.',
        'images': images}
    with (output/'annotations.json').open('x',encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f'Prepared {len(images)} images: {output}', flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples-dir',type=Path,default=paths.samples_dir())
    p.add_argument('--output',type=Path,default=paths.default_dataset())
    p.add_argument('--count',type=int,default=10)
    a=p.parse_args()
    if a.count < 1:
        p.error('count must be positive')
    prepare(a.samples_dir,a.output,a.count)
