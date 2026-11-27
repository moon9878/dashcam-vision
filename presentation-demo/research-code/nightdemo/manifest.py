"""manifest(CSV 또는 JSON) 읽기/검증과 영상 프로브.

필수 열: dataset_id, video_id, video_path
선택 열: start_sec, end_sec, reference_path, annotation_path, source, license,
         selection_reason, reference_alignment
경로는 manifest가 있는 폴더 기준으로 resolve한다(절대 경로, ../ 허용: 일반 로컬 MP4 지원).
reference_alignment는 JSON 객체 {"frame_offset": 0, "verified": true} 형태다(CSV 셀에는 JSON 문자열).
"""
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path

REQUIRED = ['dataset_id', 'video_id', 'video_path']
OPTIONAL = ['start_sec', 'end_sec', 'reference_path', 'annotation_path', 'source', 'license',
            'selection_reason', 'reference_alignment']
ID_RE = re.compile(r'[A-Za-z0-9_][A-Za-z0-9._-]{0,99}')
ALIGNMENT_KEYS = {'frame_offset', 'verified'}


def check_id(name, value):
    """ID는 캐시 폴더 이름으로 쓰이므로 안전한 문자만 허용한다('.', '..', 슬래시, 공백 거부)."""
    if not isinstance(value, str) or value in ('.', '..') or not ID_RE.fullmatch(value):
        raise ValueError(f'{name}는 영문/숫자/_/./-만 쓰는 1~100자 이름이어야 하며 "."/".."/슬래시는 거부됩니다: {value!r}')
    return value


def _opt_float(name, value, line):
    if value is None or value == '':
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{line}: {name}는 숫자여야 합니다: {value!r}') from None
    if isinstance(value, bool) or not math.isfinite(out) or out < 0:
        raise ValueError(f'{line}: {name}는 0 이상의 유한한 숫자여야 합니다: {value!r}')
    return out


def _parse_alignment(value, line):
    if value is None or value == '':
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as e:
            raise ValueError(f'{line}: reference_alignment는 JSON이어야 합니다: {e}') from None
    if not isinstance(value, dict) or set(value) != ALIGNMENT_KEYS:
        raise ValueError(f'{line}: reference_alignment는 {{"frame_offset": 정수, "verified": true/false}}여야 합니다')
    offset, verified = value['frame_offset'], value['verified']
    if isinstance(offset, bool) or not isinstance(offset, int) or not isinstance(verified, bool):
        raise ValueError(f'{line}: frame_offset는 정수, verified는 bool이어야 합니다: {value!r}')
    return {'frame_offset': offset, 'verified': verified}


def _same_file(a, b):
    if a == b:
        return True
    return a.exists() and b.exists() and os.path.samefile(a, b)


def _rows(path):
    text_path = Path(path)
    if text_path.suffix.lower() == '.json':
        data = json.loads(text_path.read_text(encoding='utf-8-sig'))
        if isinstance(data, dict):
            data = data.get('videos')
        if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
            raise ValueError('JSON manifest는 객체 배열 또는 {"videos": [...]}여야 합니다')
        return data
    with open(text_path, encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        missing = [c for c in REQUIRED if c not in header]
        if missing:
            raise ValueError(f'manifest 필수 열이 없습니다: {missing}')
        return [row for row in reader if any((v or '').strip() for v in row.values() if isinstance(v, str))]


def load_manifest(path):
    """manifest를 검증해 항목 리스트로 반환한다. 파일 존재 여부는 check_entry_files가 따로 본다."""
    path = Path(path)
    base = path.resolve().parent
    entries, seen = [], set()
    for n, row in enumerate(_rows(path), start=1):
        line = f'항목 {n}'
        unknown = sorted(set(row) - set(REQUIRED) - set(OPTIONAL))
        if unknown:
            raise ValueError(f'{line}: 알 수 없는 열(오타 확인): {unknown}')

        def get(key):
            v = row.get(key)
            if isinstance(v, str):
                v = v.strip()
                return v or None
            return v

        for key in REQUIRED:
            if get(key) is None:
                raise ValueError(f'{line}: {key}가 비어 있습니다')
        dataset_id, video_id = check_id('dataset_id', get('dataset_id')), check_id('video_id', get('video_id'))
        if (dataset_id, video_id) in seen:
            raise ValueError(f'{line}: (dataset_id, video_id) 중복: {dataset_id}/{video_id}')
        seen.add((dataset_id, video_id))

        def resolve(key):
            v = get(key)
            return None if v is None else (base / str(v)).resolve()

        video_path, reference_path, annotation_path = resolve('video_path'), resolve('reference_path'), resolve('annotation_path')
        start, end = _opt_float('start_sec', get('start_sec'), line), _opt_float('end_sec', get('end_sec'), line)
        if start is not None and end is not None and end <= start:
            raise ValueError(f'{line}: end_sec는 start_sec보다 커야 합니다: {start}~{end}')
        if reference_path is not None and _same_file(reference_path, video_path):
            raise ValueError(f'{line}: reference_path는 video_path와 같은 파일일 수 없습니다(참조 아님)')
        alignment = _parse_alignment(row.get('reference_alignment'), line)
        if alignment is not None and reference_path is None:
            raise ValueError(f'{line}: reference_alignment는 reference_path가 있을 때만 쓸 수 있습니다')
        entries.append({
            'dataset_id': dataset_id, 'video_id': video_id, 'video_path': video_path,
            'start_sec': start, 'end_sec': end, 'reference_path': reference_path,
            'annotation_path': annotation_path, 'source': get('source'), 'license': get('license'),
            'selection_reason': get('selection_reason'), 'reference_alignment': alignment})
    return entries


def check_entry_files(entry):
    """항목이 가리키는 파일이 있는지 확인해 오류 문자열(없으면 None)을 반환한다."""
    if not entry['video_path'].is_file():
        return f'영상 파일이 없습니다: {entry["video_path"]}'
    for key in ('reference_path', 'annotation_path'):
        p = entry[key]
        if p is not None and not p.is_file():
            return f'{key} 파일이 없습니다: {p}'
    return None


_HASH_CACHE = {}


def sha256_file(path, chunk=1024 * 1024):
    """파일 sha256. 같은 (경로, mtime, 크기)는 프로세스 안에서 재사용한다. 없으면 None."""
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _HASH_CACHE:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            while block := f.read(chunk):
                h.update(block)
        _HASH_CACHE[key] = h.hexdigest()
    return _HASH_CACHE[key]


def probe_video(path):
    """영상을 실제로 열어 FPS와 첫 프레임의 해상도를 읽는다."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f'영상을 열 수 없습니다: {path}')
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f'첫 프레임을 읽을 수 없습니다: {path}')
    finally:
        cap.release()
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f'영상 FPS를 읽을 수 없습니다(값 {fps}): {path}')
    height, width = frame.shape[:2]
    return {'fps': fps, 'width': int(width), 'height': int(height), 'frame_count_reported': reported}
