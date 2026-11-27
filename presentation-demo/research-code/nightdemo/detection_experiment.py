"""최종 실험 PNG에 YOLO26n 실제 탐지를 프레임당 한 번 적용하고 결과·박스 영상을 results/detection/에 만든다.

입력(읽기 전용): <root>/results/frames.jsonl · inputs_manifest.json · run_metadata.json, 그 PNG, 정상조도 참조 PNG.
출력: <root>/results/detection/ 만 새로 만든다. 기존 화질 결과(CSV/JSON/PNG/MP4/점수)는 읽기만 한다.
- 탐지 정답(GT)이 없으므로 mAP/Precision/Recall/F1/정확도는 계산하지 않는다. 탐지 수·confidence·시간은 보조 통계다.
- YOLO 입력은 화질 평가에 쓴 640×360 PNG를 디코드한 BGR uint8 배열 그대로다. 박스는 복사본에만 그리고,
  박스 그린 이미지는 어떤 모델/화질 평가에도 다시 넣지 않는다.
- 영상은 원본 PNG + 저장된 박스 JSON으로 그린다(영상마다 YOLO를 다시 돌리지 않음).
- 임시 폴더에서 전부 완성한 뒤에만 기존 detection을 .bak-detection-*로 보존하고 교체한다. 실패하면 이전 완료 결과를 그대로 둔다.
이 모듈은 ultralytics/torch를 import하지 않는다. 실제 탐지기는 load_yolo_detector에서만 지연 로드한다.
"""
import csv
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

DETECTOR_NAME = 'YOLO26n'
# 모든 방식과 정상조도 참조에 똑같이 적용하는 고정 조건(사용자 조절 없음).
DETECTOR_CONFIG = {'conf': 0.25, 'iou': 0.7, 'imgsz': 640, 'device': 'cpu', 'precision': 'float32', 'torch_threads': 2, 'warmup': 1}
ENCODER = {'codec': 'libx264', 'crf': 18, 'pix_fmt': 'yuv420p', 'movflags': '+faststart', 'input': 'rawvideo bgr24 pipe'}
LAYOUT_VERSION = 2   # 패널 배치·라벨·박스 그리기 방식이 바뀌면 올린다(캐시 identity에 포함). 2: 교차 체인·깨끗한 참조 라벨
OUT_DIR = 'detection'
WORK_PREFIX = '.detection-work-'
BACKUP_PREFIX = '.bak-detection-'
REFERENCE = 'reference'
SEGMENT_RE = re.compile(r'[A-Za-z0-9_][A-Za-z0-9._-]*')   # experiment.resolve_file과 같은 규칙(정적 제공 가능한 이름만)
SHA_RE = re.compile(r'[0-9a-f]{64}')
PACKAGES = ('ultralytics', 'torch', 'torchvision', 'numpy', 'opencv-python', 'opencv-python-headless')
FRAME_COLUMNS = ['clip_id', 'method', 'frame_id', 'source_frame_id', 'timestamp', 'input_sha256', 'detection_count',
                 'mean_confidence', 'detect_ms', 'classes', 'boxes_json']
SUMMARY_COLUMNS = ['clip_id', 'method', 'is_reference', 'frames', 'detection_count_mean', 'detection_count_std', 'total_detections',
                   'frames_with_detections', 'mean_confidence', 'confidence_denominator', 'detect_ms_mean', 'detect_ms_std', 'class_counts']
NOTES = {
    'no_ground_truth': '탐지 정답(GT) 박스가 없어 mAP·Precision·Recall·F1·정확도는 계산하지 않습니다. 모든 값은 탐지기 출력의 보조 통계입니다.',
    'count': '탐지 수가 많다고 더 좋은 것이 아닙니다(밝기 증폭으로 노이즈가 커지면 오탐이 늘 수 있음).',
    'confidence': 'mean_confidence = 해당 방식 모든 프레임의 모든 박스 confidence 합 / 총 박스 수(confidence_denominator). '
                  'conf ≥ 0.25로 걸러진 박스만의 평균이며 프레임별 평균의 평균이 아닙니다. 박스가 0개면 null.',
    'reference': '참조(reference)는 합성 열화 전의 깨끗한 주간 프레임으로 화질 FR 지표용 참조일 뿐 객체 박스 정답이 아닙니다.',
    'timing': 'detect_ms = YoloDetector 호출 전체(전처리·추론·NMS 후처리 포함)의 perf_counter 시간. PNG 읽기·해시·그리기·인코딩 제외. '
              '전체 1회 워밍업 결과는 기록·통계에서 제외. std는 모표준편차(ddof=0).',
    'input': '화질 평가에 쓴 640×360 PNG를 디코드한 BGR uint8 배열을 그대로 입력합니다. 박스는 복사본에만 그리며 다른 모델·화질 평가에 다시 넣지 않습니다.',
}
FONT = cv2.FONT_HERSHEY_SIMPLEX
# 클래스 id → 고정 BGR 색(실행마다 같은 색).
PALETTE = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207), (10, 249, 72), (23, 204, 146),
           (134, 219, 61), (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0), (147, 69, 52), (255, 115, 100),
           (236, 24, 0), (255, 56, 132), (133, 0, 82), (255, 56, 203), (200, 149, 255), (199, 55, 255)]
METHOD_LABELS = {'original': 'Original', 'zerodce': 'Zero-DCE++', 'sci': 'SCI', 'ruas': 'RUAS', 'realesrgan_aux': 'Real-ESRGAN (SR aux)',
                 'algorithm': 'Team algorithm', 'zerodce_sci': 'Zero-DCE++ -> SCI', 'sci_zerodce': 'SCI -> Zero-DCE++'}


class DetectionError(Exception):
    """탐지 실행을 실패로 끝내야 하는 오류(이전 완료 결과는 보존)."""


@dataclass
class Frame:
    clip_id: str
    method: str
    frame_id: int
    source_frame_id: object
    timestamp: object
    path: Path
    rel: str                    # 기록용 경로(root 기준, root 밖이면 절대 경로)
    array_sha256: str | None    # 기대 BGR 배열 해시. 방식: 원시 기록 output_sha256, 참조: 첫 검증 읽기 후 채움
    file_sha256: str | None     # 기대 파일 바이트 해시. 참조: inputs_manifest reference_png_sha256


# ---------------------------------------------------------------- 해시·읽기

def sha256_file(path, chunk=1024 * 1024):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def array_sha256(arr):
    """원시 기록 output_sha256과 같은 정의: np.uint8 BGR C-contiguous 배열 bytes의 SHA-256."""
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def canonical_sha256(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
                          .encode('utf-8')).hexdigest()


def _read_json(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise DetectionError(f'JSON 객체가 아닙니다: {Path(path).name}')
    return data


def _read_jsonl(path):
    out = []
    with open(path, encoding='utf-8') as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError as e:
                raise DetectionError(f'{Path(path).name} {lineno}행 JSON 오류: {e}') from None
            if not isinstance(rec, dict):
                raise DetectionError(f'{Path(path).name} {lineno}행이 JSON 객체가 아닙니다')
            out.append((lineno, rec))
    return out


def load_frame(fr, width, height):
    """PNG를 읽어 기대 해시와 대조한 BGR uint8 배열과 그 배열 해시를 돌려준다. 불일치·크기 오류는 DetectionError."""
    where = f'{fr.clip_id}/{fr.method}/frame {fr.frame_id} ({fr.rel})'
    try:
        data = fr.path.read_bytes()
    except OSError as e:
        raise DetectionError(f'프레임 PNG를 읽을 수 없습니다: {where}: {type(e).__name__}') from None
    if fr.file_sha256 is not None and hashlib.sha256(data).hexdigest() != fr.file_sha256:
        raise DetectionError(f'파일 해시 불일치(입력 manifest와 다름): {where}')
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None or arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
        raise DetectionError(f'3채널 uint8 PNG가 아닙니다: {where}')
    if arr.shape[:2] != (height, width):
        raise DetectionError(f'프레임 크기 불일치 {arr.shape[1]}×{arr.shape[0]} (기대 {width}×{height}): {where}')
    h = array_sha256(arr)
    if fr.array_sha256 is not None and h != fr.array_sha256:
        raise DetectionError(f'배열 해시 불일치(원시 기록과 다른 PNG): {where}')
    return arr, h


# ---------------------------------------------------------------- 입력 계획

def _segment(what, value):
    if not isinstance(value, str) or value in ('.', '..') or not SEGMENT_RE.fullmatch(value) or '.bak-' in value:
        raise DetectionError(f'{what}는 영문/숫자/_/./- 이름이어야 합니다: {value!r}')
    return value


def _positive_int(what, value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise DetectionError(f'{what}는 양의 정수여야 합니다: {value!r}')
    return value


def _rel(root, path):
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def load_plan(root):
    """원시 기록(frames.jsonl)과 inputs_manifest로 탐지 대상 프레임 목록을 만든다.

    반환: {'clips': [{'id', 'title', 'reference_type', 'fps', 'width', 'height', 'frame_count', 'methods': [...],
                      'excluded_methods': [...]}], 'frames': {(clip_id, method): [Frame × frame_count]}}
    방식 순서는 frames.jsonl 첫 등장 순서이고 참조(reference)는 마지막이다. PNG 기록이 하나도 없는 방식(팀원 결과 대기 등)만
    제외하며, PNG가 있는 방식의 프레임 누락·중복·범위 오류는 실패로 끝낸다.
    """
    root = Path(root)
    res = (root / 'results').resolve()
    manifest = _read_json(res / 'inputs_manifest.json')
    clips, by_id = [], {}
    for c in manifest.get('clips') or []:
        if not isinstance(c, dict):
            continue
        cid = _segment('clip id', c.get('id'))
        if cid in by_id:
            raise DetectionError(f'inputs_manifest에 클립 id 중복: {cid}')
        fps = c.get('fps')
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
            raise DetectionError(f'{cid}: fps가 올바르지 않습니다: {fps!r}')
        info = {'id': cid, 'title': c.get('title'), 'reference_type': c.get('reference_type'), 'fps': float(fps),
                'width': _positive_int(f'{cid}.width', c.get('width')), 'height': _positive_int(f'{cid}.height', c.get('height')),
                'frame_count': _positive_int(f'{cid}.frame_count', c.get('frame_count')), 'methods': [], 'excluded_methods': []}
        by_id[cid] = (info, c)
        clips.append(info)
    if not clips:
        raise DetectionError('inputs_manifest에 클립이 없습니다')

    groups, no_png = {}, Counter()
    for lineno, rec in _read_jsonl(res / 'frames.jsonl'):
        cid, method = rec.get('clip_id'), rec.get('method')
        if cid not in by_id:
            raise DetectionError(f'frames.jsonl {lineno}행: manifest에 없는 clip_id {cid!r}')
        _segment('method', method)
        if method == REFERENCE:
            raise DetectionError(f'frames.jsonl {lineno}행: method 이름 {REFERENCE!r}는 정상조도 참조용으로 예약됨')
        info, c = by_id[cid]
        if method not in info['methods']:
            info['methods'].append(method)
        png = rec.get('output_png')
        if png is None:
            no_png[(cid, method)] += 1
            continue
        fid = rec.get('frame_id')
        if isinstance(fid, bool) or not isinstance(fid, int) or not 0 <= fid < info['frame_count']:
            raise DetectionError(f'frames.jsonl {lineno}행: frame_id 범위 오류 {fid!r}')
        sha = rec.get('output_sha256')
        if not isinstance(sha, str) or not SHA_RE.fullmatch(sha):
            raise DetectionError(f'frames.jsonl {lineno}행: output_sha256이 없거나 형식 오류')
        if not isinstance(png, str) or not png or Path(png).is_absolute() or '\\' in png:
            raise DetectionError(f'frames.jsonl {lineno}행: output_png는 results 기준 상대 경로여야 합니다: {png!r}')
        path = (res / png).resolve()
        if res not in path.parents:
            raise DetectionError(f'frames.jsonl {lineno}행: output_png가 results 폴더를 벗어납니다: {png!r}')
        g = groups.setdefault((cid, method), {})
        if fid in g:
            raise DetectionError(f'frames.jsonl {lineno}행: 중복 프레임 {cid}/{method}/{fid}')
        sfids = c.get('source_frame_ids')
        sfid = rec.get('source_frame_id', sfids[fid] if isinstance(sfids, list) and len(sfids) == info['frame_count'] else None)
        if isinstance(sfids, list) and len(sfids) == info['frame_count'] and sfid != sfids[fid]:
            raise DetectionError(f'frames.jsonl {lineno}행: source_frame_id {sfid!r}가 manifest({sfids[fid]!r})와 다릅니다')
        ts = rec.get('timestamp')
        if ts is None and isinstance(c.get('timestamps'), list) and len(c['timestamps']) == info['frame_count']:
            ts = c['timestamps'][fid]
        g[fid] = Frame(cid, method, fid, sfid, ts, path, _rel(root.resolve(), path), sha, None)

    frames = {}
    for info, c in by_id.values():
        cid, n = info['id'], info['frame_count']
        kept = []
        for method in info['methods']:
            g = groups.get((cid, method), {})
            if not g:
                info['excluded_methods'].append(method)   # 출력 PNG가 하나도 없는 방식(대기/미실행)
                continue
            if no_png[(cid, method)]:
                raise DetectionError(f'{cid}/{method}: 일부 프레임만 출력 PNG가 있습니다(누락 {no_png[(cid, method)]}개)')
            missing = sorted(set(range(n)) - set(g))
            if missing:
                raise DetectionError(f'{cid}/{method}: 프레임 누락 {missing[:5]}{"…" if len(missing) > 5 else ""} (기대 {n}개)')
            frames[(cid, method)] = [g[i] for i in range(n)]
            kept.append(method)
        info['methods'] = kept
        ref_dir = c.get('reference_dir')
        if ref_dir:
            shas = c.get('reference_png_sha256') or []
            if not isinstance(shas, list) or len(shas) != n or not all(isinstance(s, str) and SHA_RE.fullmatch(s) for s in shas):
                raise DetectionError(f'{cid}: reference_png_sha256이 프레임 수({n})와 맞지 않습니다')
            ref_dir = Path(ref_dir)
            sfids, tss = c.get('source_frame_ids'), c.get('timestamps')
            refs = []
            for i in range(n):
                path = (ref_dir / f'f{i:06d}.png').resolve()
                if not path.is_file():
                    raise DetectionError(f'{cid}: 정상조도 참조 프레임 누락 f{i:06d}.png')
                refs.append(Frame(cid, REFERENCE, i, sfids[i] if isinstance(sfids, list) and len(sfids) == n else None,
                                  tss[i] if isinstance(tss, list) and len(tss) == n else None,
                                  path, _rel(root.resolve(), path), None, shas[i]))
            frames[(cid, REFERENCE)] = refs
            info['methods'].append(REFERENCE)
        if not info['methods']:
            raise DetectionError(f'{cid}: 탐지할 출력 PNG가 없습니다')
    return {'clips': clips, 'frames': frames}


def load_comparisons(root, plan):
    """run_metadata.clips[cid].videos 중 methods 목록이 있는 compare_*.mp4 → {cid: {'compare_x.mp4': [methods]}}.

    기존 비교 영상과 같은 패널 구성을 쓰기 위해서다. 목록의 방식이 탐지 대상에 없으면 실패로 끝낸다.
    """
    meta = _read_json(Path(root) / 'results' / 'run_metadata.json')
    out = {}
    for info in plan['clips']:
        cid = info['id']
        videos = ((meta.get('clips') or {}).get(cid) or {}).get('videos') or {}
        comps = {}
        for key, v in videos.items() if isinstance(videos, dict) else ():
            name = str(key).rsplit('/', 1)[-1]
            if not (name.startswith('compare_') and name.endswith('.mp4')) or not isinstance(v, dict) or not isinstance(v.get('methods'), list):
                continue
            _segment('비교 영상 이름', name)
            methods = list(v['methods'])
            unknown = [m for m in methods if m not in info['methods']]
            if not methods or unknown:
                raise DetectionError(f'{cid}/{name}: 탐지 대상에 없는 방식 {unknown}')
            comps[name] = methods
        out[cid] = comps
    return out


# ---------------------------------------------------------------- 탐지

def normalize_boxes(raw, where):
    """탐지기 출력 → 기록용 [{'class_id','class_name','xyxy','confidence'}]. NaN/역전 좌표/범위 밖 confidence는 실패."""
    if not isinstance(raw, (list, tuple)):
        raise DetectionError(f'탐지기 출력이 목록이 아닙니다: {where}')
    out = []
    for d in raw:
        try:
            cid = d['class_id']
            if isinstance(cid, bool) or int(cid) != cid or int(cid) < 0:
                raise ValueError(f'class_id {cid!r}')
            xyxy = [float(v) for v in d['xyxy']]
            conf = float(d['confidence'])
        except (KeyError, TypeError, ValueError) as e:
            raise DetectionError(f'탐지 박스 형식 오류({e}): {where}') from None
        if len(xyxy) != 4 or not all(math.isfinite(v) for v in xyxy) or xyxy[2] < xyxy[0] or xyxy[3] < xyxy[1]:
            raise DetectionError(f'탐지 박스 좌표 오류 {xyxy}: {where}')
        if not (math.isfinite(conf) and 0 <= conf <= 1):
            raise DetectionError(f'confidence 범위 오류 {conf}: {where}')
        out.append({'class_id': int(cid), 'class_name': str(d.get('class_name', cid)), 'xyxy': xyxy, 'confidence': conf})
    return out


def run_detection(plan, detector, clock=time.perf_counter, warmup=DETECTOR_CONFIG['warmup'], log=None):
    """모든 (클립, 방식/참조, 프레임)에 detector(bgr)를 정확히 한 번 호출해 프레임 기록 목록을 돌려준다.

    워밍업은 첫 프레임으로 전체 1회(결과 버림, 시간 미측정). 시간은 detector 호출만 잰다.
    호출 전후 입력 배열 해시가 같아야 한다(탐지기가 원본을 바꾸지 않았음을 확인).
    """
    records, warmed = [], False
    sizes = {c['id']: (c['width'], c['height']) for c in plan['clips']}
    for info in plan['clips']:
        cid = info['id']
        for method in info['methods']:
            if log:
                log(f'탐지: {cid}/{method} ({len(plan["frames"][(cid, method)])}프레임)')
            for fr in plan['frames'][(cid, method)]:
                arr, h = load_frame(fr, *sizes[cid])
                fr.array_sha256 = h   # 참조는 여기서 배열 해시가 정해지고, 영상 생성 시 다시 대조한다
                where = f'{cid}/{method}/frame {fr.frame_id}'
                try:
                    if not warmed:
                        for _ in range(warmup):
                            detector(arr)
                        # Ultralytics의 첫 CPU predictor 초기화가 torch 스레드를 8로 바꿀 수 있다.
                        # 초기화·워밍업을 제외한 모든 실측 호출에는 지정한 2스레드를 다시 적용한다.
                        if getattr(detector, 'observed_device', None) == 'cpu':
                            import torch
                            torch.set_num_threads(DETECTOR_CONFIG['torch_threads'])
                        warmed = True
                    t0 = clock()
                    raw = detector(arr)
                    ms = (clock() - t0) * 1000.0
                except DetectionError:
                    raise
                except Exception as e:
                    raise DetectionError(f'추론 예외 {type(e).__name__}: {e} ({where})') from e
                if array_sha256(arr) != h:
                    raise DetectionError(f'탐지기가 입력 배열을 변경했습니다: {where}')
                if not math.isfinite(ms) or ms < 0:
                    raise DetectionError(f'탐지 시간 측정 오류 {ms}: {where}')
                boxes = normalize_boxes(raw, where)
                confs = [b['confidence'] for b in boxes]
                records.append({'clip_id': cid, 'method': method, 'frame_id': fr.frame_id, 'source_frame_id': fr.source_frame_id,
                                'timestamp': fr.timestamp, 'input_png': fr.rel, 'input_sha256': h, 'boxes': boxes,
                                'detection_count': len(boxes), 'mean_confidence': sum(confs) / len(confs) if confs else None,
                                'detect_ms': ms})
    return records


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _std(xs):
    if not xs:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))   # ddof=0


def method_stats(recs):
    """한 (클립, 방식)의 보조 통계. mean_confidence는 모든 박스 confidence의 가중 평균(분모 = 총 박스 수)."""
    counts = [r['detection_count'] for r in recs]
    ms = [r['detect_ms'] for r in recs]
    confs = [b['confidence'] for r in recs for b in r['boxes']]
    classes = Counter(b['class_name'] for r in recs for b in r['boxes'])
    return {'frames': len(recs), 'detection_count_mean': _mean(counts), 'detection_count_std': _std(counts),
            'total_detections': len(confs), 'frames_with_detections': sum(1 for c in counts if c > 0),
            'mean_confidence': sum(confs) / len(confs) if confs else None, 'confidence_denominator': len(confs),
            'detect_ms_mean': _mean(ms), 'detect_ms_std': _std(ms),
            'class_counts': dict(sorted(classes.items(), key=lambda kv: (-kv[1], kv[0])))}


# ---------------------------------------------------------------- 그리기·영상

def grid_shape(n):
    """(rows, cols). 3개 이하는 1행, 그보다 많으면 ceil(n/2)열(기존 비교 영상과 같은 배치)."""
    if n <= 3:
        return 1, n
    cols = math.ceil(n / 2)
    return math.ceil(n / cols), cols


def method_label(method, reference_type=None):
    if method == REFERENCE:
        return 'CLEAN REF (pre-degradation)' if reference_type == 'synthetic' else 'REFERENCE'
    if method == 'original' and reference_type == 'synthetic':
        return 'Degraded input'
    m = re.fullmatch(r'(.*)_p(\d+)', method)
    if m and m.group(1) in METHOD_LABELS:
        return f'{METHOD_LABELS[m.group(1)]} pass {m.group(2)}'
    t = re.fullmatch(r'algorithm_(.+)', method)
    if t and t.group(1) in METHOD_LABELS:
        return f'Team -> {METHOD_LABELS[t.group(1)]}'
    return METHOD_LABELS.get(method, method)


def _text_color(bgr):
    return (0, 0, 0) if 0.114 * bgr[0] + 0.587 * bgr[1] + 0.299 * bgr[2] > 140 else (255, 255, 255)


def draw_boxes(bgr, boxes):
    """원본 배열은 건드리지 않고 복사본에 박스·'클래스 confidence' 라벨을 그린다. 좌표는 이미지 안으로 자른다."""
    img = bgr.copy()
    h, w = img.shape[:2]
    for b in boxes:
        x1, y1, x2, y2 = b['xyxy']
        x1, x2 = (int(round(min(max(v, 0), w - 1))) for v in (x1, x2))
        y1, y2 = (int(round(min(max(v, 0), h - 1))) for v in (y1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        color = PALETTE[b['class_id'] % len(PALETTE)]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = f'{b["class_name"]} {b["confidence"]:.2f}'
        (tw, th), base = cv2.getTextSize(label, FONT, 0.45, 1)
        top = y1 - th - base - 4 if y1 - th - base - 4 >= 0 else min(y1 + 2, max(0, h - th - base - 4))
        left = min(x1, max(0, w - tw - 4))
        cv2.rectangle(img, (left, top), (left + tw + 4, top + th + base + 4), color, -1)
        cv2.putText(img, label, (left + 2, top + th + 2), FONT, 0.45, _text_color(color), 1, cv2.LINE_AA)
    return img


def _put_banner(img, text, org_bottom, bg, fg=(255, 255, 255), scale=0.5):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    x, y = org_bottom
    cv2.rectangle(img, (x, y - th - base - 4), (min(img.shape[1] - 1, x + tw + 8), y), bg, -1)
    cv2.putText(img, text, (x + 4, y - base - 2), FONT, scale, fg, 1, cv2.LINE_AA)


def render_panel(fr, rec, width, height, reference_type):
    """원본 PNG(해시 재대조) + 저장된 박스 → 라벨·프레임 스탬프가 붙은 패널. 그리기 전후 원본 배열 해시를 확인한다."""
    arr, h = load_frame(fr, width, height)
    if rec['input_sha256'] != h:
        raise DetectionError(f'영상 생성 중 입력 해시가 탐지 때와 다릅니다: {fr.clip_id}/{fr.method}/frame {fr.frame_id}')
    img = draw_boxes(arr, rec['boxes'])
    if array_sha256(arr) != h:
        raise DetectionError(f'박스 그리기 중 원본 배열이 바뀌었습니다: {fr.clip_id}/{fr.method}/frame {fr.frame_id}')
    ref = fr.method == REFERENCE
    _put_banner(img, f'{method_label(fr.method, reference_type)} + {DETECTOR_NAME}', (0, 22), (20, 90, 200) if ref else (0, 0, 0))
    ts = rec['timestamp']
    stamp = f'frame {fr.frame_id}' + (f'  t={ts:.3f}s' if isinstance(ts, (int, float)) and math.isfinite(ts) else '')
    _put_banner(img, stamp, (0, height), (0, 0, 0), scale=0.45)
    return img


def compose(panels, width, height):
    rows, cols = grid_shape(len(panels))
    canvas = np.zeros((rows * height, cols * width, 3), np.uint8)
    for i, p in enumerate(panels):
        r, c = divmod(i, cols)
        canvas[r * height:(r + 1) * height, c * width:(c + 1) * width] = p
    return canvas


class FfmpegWriter:
    """BGR 프레임을 하나씩 ffmpeg stdin으로 보내 libx264 crf18 yuv420p +faststart MP4를 만든다(중간 JPEG·전체 버퍼 없음)."""

    def __init__(self, path, width, height, fps, ffmpeg=None):
        exe = ffmpeg or shutil.which('ffmpeg')
        if not exe:
            raise DetectionError('ffmpeg를 찾을 수 없습니다(PATH)')
        if width % 2 or height % 2:
            raise DetectionError(f'yuv420p는 짝수 크기만 지원합니다: {width}×{height}')
        self.size, self._err = (width, height), tempfile.TemporaryFile()
        rate = f'{fps:g}'
        cmd = [exe, '-hide_banner', '-nostdin', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
               '-s', f'{width}x{height}', '-r', rate, '-i', 'pipe:0', '-an', '-c:v', ENCODER['codec'], '-crf', str(ENCODER['crf']),
               '-pix_fmt', ENCODER['pix_fmt'], '-movflags', ENCODER['movflags'], '-r', rate, str(path)]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._err)
        self.frames = 0

    def _stderr(self):
        self._err.seek(0)
        return self._err.read()[-2000:].decode('utf-8', 'replace').strip()

    def write(self, frame):
        w, h = self.size
        if frame.shape != (h, w, 3) or frame.dtype != np.uint8:
            raise DetectionError(f'인코딩 프레임 크기 오류 {frame.shape}')
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except (BrokenPipeError, OSError):
            err = self.abort()
            raise DetectionError(f'ffmpeg 파이프 오류: {err}') from None
        self.frames += 1

    def close(self):
        self._proc.stdin.close()
        code = self._proc.wait()
        err = self._stderr()
        self._err.close()
        if code != 0:
            raise DetectionError(f'ffmpeg 실패(코드 {code}): {err}')

    def abort(self):
        try:
            self._proc.kill()
            self._proc.wait()
        except OSError:
            pass
        err = self._stderr() if not self._err.closed else ''
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        if not self._err.closed:
            self._err.close()
        return err


def encode_video(path, methods, info, plan, recs_by_key, writer_factory):
    """methods 패널을 같은 frame_id로 묶어 한 프레임씩 그려 인코딩한다. 반환: 기록된 프레임 수와 크기."""
    cid, w, h, n = info['id'], info['width'], info['height'], info['frame_count']
    rows, cols = grid_shape(len(methods))
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = writer_factory(path, cols * w, rows * h, info['fps'])
    try:
        for i in range(n):
            panels = [render_panel(plan['frames'][(cid, m)][i], recs_by_key[(cid, m)][i], w, h, info['reference_type']) for m in methods]
            writer.write(compose(panels, w, h))
        writer.close()
    except BaseException:
        writer.abort()
        raise
    return {'frames': n, 'fps': info['fps'], 'width': cols * w, 'height': rows * h}


def render_videos(plan, comparisons, recs_by_key, out, writer_factory, log=None):
    videos = []
    for info in plan['clips']:
        cid = info['id']
        jobs = [(f'{cid}/{m}/display.mp4', [m]) for m in info['methods']]
        jobs += [(f'{cid}/{name}', ms) for name, ms in comparisons.get(cid, {}).items()]
        for rel, methods in jobs:
            if log:
                log(f'영상: {rel}')
            meta = encode_video(out / rel, methods, info, plan, recs_by_key, writer_factory)
            videos.append({'path': rel, **meta, 'methods': methods})
    return videos


# ---------------------------------------------------------------- 실행 정보·캐시

def resolve_weights(assets_path):
    """assets JSON의 yolo.weights(상대 경로는 assets 파일 기준). 실제 파일이 없으면 실패(자동 다운로드 금지)."""
    assets_path = Path(assets_path)
    try:
        data = json.loads(assets_path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise DetectionError(f'assets 파일을 읽을 수 없습니다: {assets_path} ({type(e).__name__})') from None
    w = ((data.get('yolo') if isinstance(data, dict) else None) or {}).get('weights')
    if not isinstance(w, str) or not w:
        raise DetectionError('assets에 yolo.weights가 없습니다')
    p = Path(w)
    p = (p if p.is_absolute() else assets_path.resolve().parent / p).resolve()
    if not p.is_file():
        raise DetectionError(f'YOLO 가중치 파일이 없습니다(자동 다운로드하지 않음): {p}')
    return p


def load_yolo_detector(weights):
    """기존 nightdemo.models.YoloDetector를 고정 조건(conf .25, iou .7, imgsz 640, cpu, FP32, torch 2스레드)으로 로드한다."""
    weights = Path(weights)
    if not weights.is_file():   # ultralytics는 없는 이름을 받으면 내려받으려 하므로 먼저 막는다
        raise DetectionError(f'YOLO 가중치 파일이 없습니다(자동 다운로드하지 않음): {weights}')
    import torch
    torch.set_num_threads(DETECTOR_CONFIG['torch_threads'])
    from .models import YoloDetector
    c = DETECTOR_CONFIG
    return YoloDetector(weights, c['conf'], c['iou'], c['imgsz'], c['device'])


def observed_detector(detector):
    """실제로 관측된 장치·정밀도·스레드(알 수 없으면 None). 가짜 탐지기에서는 대부분 None."""
    import sys
    out = {'device': getattr(detector, 'observed_device', None), 'precision': None, 'torch_threads': None}
    try:
        dtype = next(detector.model.model.parameters()).dtype
        out['precision'] = str(dtype).replace('torch.', '')
    except Exception:   # 가짜 탐지기·구조 변경 시 관측 불가로 남긴다
        pass
    torch = sys.modules.get('torch')
    if torch is not None:
        try:
            out['torch_threads'] = torch.get_num_threads()
        except Exception:
            pass
    return out


def detector_source_sha256():
    from . import models
    return hashlib.sha256(inspect.getsource(models.YoloDetector).encode('utf-8')).hexdigest()


def code_hashes(code_files=(), detector_source=None):
    """캐시 identity용 코드 해시: 이 모듈, CLI 스크립트, 기존 YoloDetector 소스만(UI/API 변경은 재추론 조건 아님)."""
    out = {'nightdemo/detection_experiment.py': sha256_file(__file__)}
    for p in code_files:
        p = Path(p)
        out[f'{p.parent.name}/{p.name}'] = sha256_file(p)
    out['nightdemo.models.YoloDetector'] = detector_source if detector_source is not None else detector_source_sha256()
    return out


def package_versions():
    out = {}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def cached_summary(final, identity):
    """완료 상태이고 identity가 같으며 기록 파일·영상이 모두 있으면 기존 summary, 아니면 None."""
    try:
        s = _read_json(final / 'summary.json')
    except (OSError, ValueError, DetectionError):
        return None
    if s.get('status') != 'complete' or s.get('identity') != identity:
        return None
    files = ['frames.jsonl', 'frames.csv', 'summary.csv'] + [v.get('path') for v in s.get('videos') or [] if isinstance(v, dict)]
    if not all(isinstance(f, str) and (final / f).is_file() for f in files):
        return None
    return s


def _write_text(path, text):
    with open(path, 'x', encoding='utf-8', newline='') as f:
        f.write(text)


def write_records(out, records):
    with open(out / 'frames.jsonl', 'x', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n')
    with open(out / 'frames.csv', 'x', encoding='utf-8', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(FRAME_COLUMNS)
        for r in records:
            classes = Counter(b['class_name'] for b in r['boxes'])
            wr.writerow([r['clip_id'], r['method'], r['frame_id'], r['source_frame_id'], r['timestamp'], r['input_sha256'],
                         r['detection_count'], '' if r['mean_confidence'] is None else r['mean_confidence'], r['detect_ms'],
                         ';'.join(f'{k}:{v}' for k, v in sorted(classes.items())),
                         json.dumps(r['boxes'], ensure_ascii=False, allow_nan=False)])


def write_summary_csv(out, summary):
    with open(out / 'summary.csv', 'x', encoding='utf-8', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(SUMMARY_COLUMNS)
        for cid, c in summary['clips'].items():
            for method, m in c['methods'].items():
                wr.writerow([cid, method, method == REFERENCE] +
                            ['' if m[k] is None else (json.dumps(m[k], ensure_ascii=False) if k == 'class_counts' else m[k])
                             for k in SUMMARY_COLUMNS[3:]])


def _swap_in(work, final):
    """완성된 work를 detection으로 교체. 기존 결과는 .bak-detection-*로 보존(자동 삭제 없음), 실패 시 되돌린다."""
    backup = None
    if final.exists():
        backup = final.parent / f'{BACKUP_PREFIX}{time.strftime("%Y%m%d-%H%M%S")}-{uuid.uuid4().hex[:6]}'
        os.rename(final, backup)
    try:
        os.rename(work, final)
    except OSError:
        if backup is not None:
            os.rename(backup, final)
        raise
    return backup


# ---------------------------------------------------------------- 진입점

def build(root, assets, *, detector_factory=None, force=False, writer_factory=FfmpegWriter, clock=time.perf_counter,
          code_files=(), detector_source=None, log=print):
    """탐지 결과를 만들거나(identity가 같으면) 재사용한다.

    detector_factory(weights_path) → detector(bgr) → [{'class_id','class_name','xyxy','confidence'}]. 기본은 load_yolo_detector.
    반환: {'reused': bool, 'summary': dict, 'path': Path, 'backup': Path|None}. 실패하면 DetectionError 등을 던지고
    기존 detection/은 그대로 둔다(임시 폴더만 지움).
    """
    root = Path(root).resolve()
    res = root / 'results'
    frames_path, manifest_path = res / 'frames.jsonl', res / 'inputs_manifest.json'
    for p in (frames_path, manifest_path):
        if not p.is_file():
            raise DetectionError(f'원시 결과 파일이 없습니다: {p}')
    if writer_factory is FfmpegWriter and not shutil.which('ffmpeg'):   # 2040프레임 추론 후에야 실패하지 않게 먼저 확인
        raise DetectionError('ffmpeg를 찾을 수 없습니다(PATH)')
    src_frames_sha, src_manifest_sha = sha256_file(frames_path), sha256_file(manifest_path)
    weights = resolve_weights(assets)
    weights_sha = sha256_file(weights)
    plan = load_plan(root)
    comparisons = load_comparisons(root, plan)
    identity_inputs = {'source_frames_sha256': src_frames_sha, 'source_manifest_sha256': src_manifest_sha,
                       'weights_sha256': weights_sha, 'config': DETECTOR_CONFIG, 'encoder': ENCODER, 'layout_version': LAYOUT_VERSION,
                       'comparisons': comparisons, 'code_sha256': code_hashes(code_files, detector_source),
                       'packages': package_versions()}
    # 원시 JSON이 그대로여도 PNG가 바뀌거나 없어졌으면 캐시를 재사용하지 않는다.
    png_hash = hashlib.sha256()
    for (cid, method), source_frames in plan['frames'].items():
        for fr in source_frames:
            try:
                file_hash = sha256_file(fr.path)
            except OSError as e:
                raise DetectionError(f'프레임 PNG를 읽을 수 없습니다: {cid}/{method}/{fr.frame_id}: {type(e).__name__}') from None
            png_hash.update(f'{cid}/{method}/{fr.frame_id}:{file_hash}\n'.encode())
    identity_inputs['source_png_files_sha256'] = png_hash.hexdigest()
    identity = canonical_sha256(identity_inputs)
    final = res / OUT_DIR
    if not force:
        cached = cached_summary(final, identity)
        if cached is not None:
            log('동일 identity의 완료 결과가 있어 추론·인코딩 없이 재사용합니다(--force로 다시 실행)')
            return {'reused': True, 'summary': cached, 'path': final, 'backup': None}

    work = res / f'{WORK_PREFIX}{uuid.uuid4().hex}'
    work.mkdir()
    try:
        try:
            detector = (detector_factory or load_yolo_detector)(weights)
        except Exception as e:
            raise DetectionError(f'탐지기 로드 실패: {type(e).__name__}: {e}') from e
        records = run_detection(plan, detector, clock, log=log)
        observed = observed_detector(detector)
        if detector_factory is None and (observed['device'] != 'cpu' or observed['precision'] != 'float32' or observed['torch_threads'] != 2):
            raise DetectionError(f'실제 탐지 장치/정밀도/스레드가 고정 조건과 다릅니다: {observed}')
        recs_by_key = {}
        for r in records:
            recs_by_key.setdefault((r['clip_id'], r['method']), []).append(r)
        write_records(work, records)
        videos = render_videos(plan, comparisons, recs_by_key, work, writer_factory, log)
        if sha256_file(frames_path) != src_frames_sha or sha256_file(manifest_path) != src_manifest_sha:
            raise DetectionError('실행 중 원시 기록(frames.jsonl/inputs_manifest.json)이 바뀌었습니다')
        clips = {}
        for info in plan['clips']:
            cid = info['id']
            clips[cid] = {'title': info['title'], 'reference_type': info['reference_type'], 'fps': info['fps'],
                          'width': info['width'], 'height': info['height'], 'frame_count': info['frame_count'],
                          'methods': {m: {**method_stats(recs_by_key[(cid, m)]), 'is_reference': m == REFERENCE,
                                          'display_video': f'{cid}/{m}/display.mp4'} for m in info['methods']},
                          'comparisons': comparisons.get(cid, {}), 'excluded_methods': info['excluded_methods']}
        summary = {
            'status': 'complete', 'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
            'source_frames_sha256': src_frames_sha, 'source_manifest_sha256': src_manifest_sha, 'identity': identity,
            'identity_inputs': {k: v for k, v in identity_inputs.items() if not k.startswith('source_')},
            'detector': {'name': DETECTOR_NAME, 'weights_sha256': weights_sha, **DETECTOR_CONFIG, 'no_ground_truth': True,
                         'observed': observed, 'timing': NOTES['timing']},
            'notes': NOTES, 'clips': clips, 'total_frames': len(records), 'videos': videos, 'errors': []}
        write_summary_csv(work, summary)
        _write_text(work / 'summary.json', json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False) + '\n')   # 완료 표시는 마지막
        backup = _swap_in(work, final)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return {'reused': False, 'summary': summary, 'path': final, 'backup': backup}
