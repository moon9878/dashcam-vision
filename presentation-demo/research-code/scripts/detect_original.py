"""원본 프레임에 고정 YOLO 가중치를 적용해 탐지 기준선 JSON을 만든다.

입력은 영상별 UTF-8 frames.csv(열 frame_id,image_path)다. frame_id는 중복 없는 0 기반
원본 프레임 번호이고, image_path는 CSV가 있는 디렉터리 기준 상대 경로다.
가중치는 로컬 파일 경로를 명시해야 하며 자동 다운로드는 하지 않는다.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import platform
import re
import sys
import time
from pathlib import Path

COLUMNS = ['frame_id', 'image_path']
DEFAULT_CONF, DEFAULT_IOU, DEFAULT_IMGSZ, DEFAULT_DEVICE, DEFAULT_WARMUP = 0.25, 0.7, 640, 'cpu', 1
DEVICE_RE = re.compile(r'cpu|mps|cuda(:[0-9]+)?')
PACKAGES = ['ultralytics', 'torch', 'torchvision', 'numpy', 'opencv-python']


def read_frames(csv_path):
    """frames.csv를 검증해 [{'frame_id', 'image_path'(절대), 'name'(CSV 표기)}]를 frame_id 순으로 반환한다."""
    csv_path = Path(csv_path)
    base = csv_path.resolve().parent
    with open(csv_path, encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != COLUMNS:
            raise ValueError(f'frames.csv 헤더는 {COLUMNS}여야 합니다: {header}')
        rows, seen = [], set()
        for line, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != 2:
                raise ValueError(f'{line}행: 열은 {len(COLUMNS)}개여야 합니다')
            raw_id, name = row
            if not raw_id.isascii() or not raw_id.isdigit():
                raise ValueError(f'{line}행: frame_id는 0 이상의 정수여야 합니다: {raw_id!r}')
            frame_id = int(raw_id)
            if frame_id in seen:
                raise ValueError(f'{line}행: frame_id 중복: {frame_id}')
            seen.add(frame_id)
            rel = Path(name)
            if not name or rel.is_absolute() or '\\' in name:
                raise ValueError(f'{line}행: image_path는 CSV 기준 상대 경로여야 합니다: {name!r}')
            path = (base / rel).resolve()
            if base != path and base not in path.parents:
                raise ValueError(f'{line}행: image_path가 CSV 디렉터리를 벗어납니다: {name!r}')
            if not path.is_file():
                raise FileNotFoundError(f'{line}행: 이미지가 없습니다: {name}')
            rows.append({'frame_id': frame_id, 'image_path': path, 'name': name})
    if not rows:
        raise ValueError('frames.csv에 프레임이 없습니다')
    return sorted(rows, key=lambda r: r['frame_id'])


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _check_unit(name, v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1:
        raise ValueError(f'{name}은 0~1 범위의 숫자여야 합니다: {v!r}')


def check_warmup(warmup):
    if not _is_int(warmup) or warmup < 0:
        raise ValueError(f'warmup은 0 이상의 정수여야 합니다: {warmup!r}')


def validate_settings(conf, iou, imgsz, device, warmup):
    """실험 설정의 범위와 형식을 검증한다."""
    _check_unit('conf', conf)
    _check_unit('iou', iou)
    if not _is_int(imgsz) or imgsz <= 0:
        raise ValueError(f'imgsz는 양의 정수여야 합니다: {imgsz!r}')
    if not isinstance(device, str) or not DEVICE_RE.fullmatch(device):
        raise ValueError(f'device는 cpu, mps, cuda, cuda:N 중 하나여야 합니다: {device!r}')
    check_warmup(warmup)


def check_video_id(video_id):
    if not isinstance(video_id, str) or not video_id.strip():
        raise ValueError(f'video_id는 비어 있지 않은 문자열이어야 합니다: {video_id!r}')


def _class_id(v):
    if isinstance(v, bool):
        raise ValueError(f'class_id는 bool일 수 없습니다: {v!r}')
    if isinstance(v, float):
        if not v.is_integer():
            raise ValueError(f'class_id는 정수여야 합니다: {v!r}')
        v = int(v)
    try:
        out = int(v) if int(v) == v else None
    except (TypeError, ValueError, OverflowError):
        out = None
    if out is None or out < 0:
        raise ValueError(f'class_id는 0 이상의 정수여야 합니다: {v!r}')
    return out


def check_detection(det):
    """모델 호출이 돌려준 탐지 하나를 JSON 기록용 dict로 검증·정규화한다."""
    box = [float(v) for v in det['xyxy']]
    conf = float(det['confidence'])
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError(f'xyxy는 유한한 숫자 4개여야 합니다: {det["xyxy"]}')
    if box[2] < box[0] or box[3] < box[1]:
        raise ValueError(f'xyxy 좌표 순서가 역전되었습니다(x1<=x2, y1<=y2 필요): {box}')
    if not (math.isfinite(conf) and 0 <= conf <= 1):
        raise ValueError(f'confidence는 0~1이어야 합니다: {conf}')
    return {'class_id': _class_id(det['class_id']), 'class_name': str(det['class_name']), 'xyxy': box, 'confidence': conf}


def detect_frames(frames, predict, clock=time.perf_counter, warmup=0, synchronize=None, video_id=None):
    """각 프레임에 predict(image_path)를 호출하고 호출 지연(ms)을 잰다. 탐지 0건도 기록한다.

    warmup>0이면 첫 이미지로 별도 추론을 그만큼 먼저 수행한다. 워밍업은 clock을 쓰지 않고
    결과에도 넣지 않으며, 모든 원본 프레임은 그대로 측정·기록된다. synchronize가 있으면
    측정마다 synchronize → 시작 clock → predict → synchronize → 종료 clock 순으로 호출한다.
    """
    check_warmup(warmup)
    if video_id is not None:
        check_video_id(video_id)
    if frames:
        for _ in range(warmup):
            predict(frames[0]['image_path'])
    records = []
    for frame in frames:
        if synchronize:
            synchronize()
        start = clock()
        found = predict(frame['image_path'])
        if synchronize:
            synchronize()
        latency_ms = (clock() - start) * 1000
        dets = [check_detection(d) for d in found]
        record = {'frame_id': frame['frame_id'], 'image_path': frame['name'],
                  'detection_count': len(dets), 'detections': dets, 'latency_ms': latency_ms}
        if video_id is not None:
            record = {'video_id': video_id, **record}
        records.append(record)
    return records


def load_yolo(weights, conf=DEFAULT_CONF, iou=DEFAULT_IOU, imgsz=DEFAULT_IMGSZ, device=DEFAULT_DEVICE):
    """로컬 가중치로 ultralytics YOLO를 불러 predict(image_path) 함수를 반환한다. 다운로드하지 않는다.

    predict.observed_device에는 추론 후 ultralytics가 실제로 사용한 장치(알 수 없으면 None)가 기록된다.
    """
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(f'가중치 파일이 없습니다(자동 다운로드하지 않음): {weights}')
    from ultralytics import YOLO  # 선택 의존성: 테스트와 --help에는 필요 없다
    model = YOLO(str(weights))

    def predict(image_path):
        result = model.predict(str(image_path), conf=conf, iou=iou, imgsz=imgsz, device=device, verbose=False)[0]
        observed = getattr(getattr(model, 'predictor', None), 'device', None)
        predict.observed_device = None if observed is None else str(observed)
        names = result.names
        return [{'class_id': int(c), 'class_name': names[int(c)], 'xyxy': xyxy.tolist(), 'confidence': float(s)}
                for xyxy, c, s in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf)]
    predict.observed_device = None
    return predict


def call_loader(loader, weights, conf, config):
    """loader(weights, conf)를 부르되 시그니처가 받는 설정 kwargs만 함께 넘긴다. (predict, 넘긴 키)를 반환한다."""
    try:
        params = inspect.signature(loader).parameters
    except (TypeError, ValueError):
        params = {}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs = dict(config)
    else:
        named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        kwargs = {k: v for k, v in config.items() if k in params and params[k].kind in named}
    return loader(weights, conf, **kwargs), sorted(kwargs)


def sha256_file(path, chunk=1024 * 1024):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def package_versions():
    out = {}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def _same_file(a, b):
    a, b = Path(a), Path(b)
    if a.resolve() == b.resolve():
        return True
    return a.exists() and b.exists() and os.path.samefile(a, b)


def _mps_synchronizer():
    import torch  # MPS 측정에만 필요하다
    return torch.mps.synchronize


def write_report(path, report, overwrite=False):
    """직렬화를 마친 뒤 연다. 기본은 exclusive open('x')이고 overwrite일 때만 'w'를 쓴다."""
    path = Path(path)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, 'w' if overwrite else 'x', encoding='utf-8') as f:
            f.write(text)
    except FileExistsError:
        raise FileExistsError(f'출력 파일이 이미 있습니다(--overwrite로 덮어쓰기): {path}') from None


def run(frames_csv, weights, output, conf=DEFAULT_CONF, overwrite=False, loader=load_yolo, clock=time.perf_counter,
        video_id=None, iou=DEFAULT_IOU, imgsz=DEFAULT_IMGSZ, device=DEFAULT_DEVICE, warmup=DEFAULT_WARMUP,
        synchronizer=None, fake_model=None):
    """탐지 기준선 report를 만들어 output에 기록한다.

    fake_model이 None이면 기본 load_yolo는 False, 주입된 loader는 True로 기록한다.
    """
    validate_settings(conf, iou, imgsz, device, warmup)
    if fake_model is None:
        fake_model = loader is not load_yolo
    elif not isinstance(fake_model, bool):
        raise ValueError(f'fake_model은 bool 또는 None이어야 합니다: {fake_model!r}')
    if video_id is None:
        video_id, video_id_source = str(Path(frames_csv).resolve().parent), 'csv_parent_path'
    else:
        check_video_id(video_id)
        video_id_source = 'user'

    frames = read_frames(frames_csv)
    weights_path = Path(weights).resolve()
    inputs = [Path(frames_csv), weights_path] + [f['image_path'] for f in frames]
    if any(_same_file(output, p) for p in inputs):
        raise ValueError(f'출력 경로가 입력 CSV/이미지/가중치와 겹칩니다: {output}')
    if Path(output).exists() and not overwrite:
        raise FileExistsError(f'출력 파일이 이미 있습니다(--overwrite로 덮어쓰기): {output}')

    if weights_path.is_file():
        weights_sha256 = sha256_file(weights_path)
    elif fake_model:
        weights_sha256 = None
    else:
        raise FileNotFoundError(f'가중치 파일이 없습니다(자동 다운로드하지 않음): {weights}')

    if synchronizer is None and device.startswith('mps'):
        synchronizer = _mps_synchronizer()
    config = {'iou': iou, 'imgsz': imgsz, 'device': device}
    predict, passed = call_loader(loader, weights, conf, config)
    records = detect_frames(frames, predict, clock, warmup=warmup, synchronize=synchronizer, video_id=video_id)
    report = {
        'video_id': video_id, 'video_id_source': video_id_source,
        'weights': str(weights), 'weights_abs_path': str(weights_path), 'weights_sha256': weights_sha256,
        'fake_model': fake_model,
        'confidence_threshold': conf,
        'config': {'conf': conf, 'iou': iou, 'imgsz': imgsz, 'device': device, 'warmup': warmup},
        'loader_config_passed': passed,
        'warmup': {'count': warmup, 'excluded_from_results': True, 'excluded_from_timing': True},
        'device': {'requested': device, 'observed': getattr(predict, 'observed_device', None),
                   'synchronized': synchronizer is not None},
        'environment': {'python': sys.version, 'platform': platform.platform(), 'packages': package_versions()},
        'frames_csv': str(frames_csv),
        'frames': records,
    }
    write_report(output, report, overwrite)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--frames-csv', required=True)
    p.add_argument('--weights', required=True, help='로컬 YOLO 가중치 파일 경로')
    p.add_argument('--output', required=True, help='결과 JSON 경로')
    p.add_argument('--video-id', required=True, help='영상 고유 식별자(여러 영상 수집 시 서로 달라야 함)')
    p.add_argument('--conf', type=float, default=DEFAULT_CONF)
    p.add_argument('--iou', type=float, default=DEFAULT_IOU)
    p.add_argument('--imgsz', type=int, default=DEFAULT_IMGSZ)
    p.add_argument('--device', default=DEFAULT_DEVICE, help='cpu, mps, cuda, cuda:N')
    p.add_argument('--warmup', type=int, default=DEFAULT_WARMUP, help='첫 이미지 별도 워밍업 추론 횟수')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args(argv)
    try:
        report = run(a.frames_csv, a.weights, a.output, a.conf, a.overwrite, video_id=a.video_id,
                     iou=a.iou, imgsz=a.imgsz, device=a.device, warmup=a.warmup)
    except (ValueError, OSError, ImportError) as e:
        print(f'오류: {e}', file=sys.stderr)
        return 1
    print(f'{len(report["frames"])}개 프레임 기록: {a.output}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
