"""이미 측정한 전통 기법(감마 γ=0.5 · CLAHE Lab-L) 결과를 기존 합성 화질 열화 실험 root에 정식 비교 방식으로 합쳐 새 root를 만든다.

입력(읽기 전용)
- 기존 root: results/{summary,inputs_manifest,run_metadata}.json · frames.jsonl · 클립 폴더(PNG·MP4) · detection/(YOLO 기록·영상).
- 전통 폴더: 요약 JSON(status·clips·macro·parameters·environment·source_frames_sha256·script_sha256)과 프레임 기록 JSONL
  (clip·method·frame_id·timestamp·input/output_sha256·algorithm_ms·화질 5종·진단·boxes·count), 기법 출력 PNG.
출력(새 root만, 이미 있으면 거부): 기존 14클립·10방식 결과 그대로 + gamma_05·clahe_lab.

원칙
- 모델·IQA·YOLO 추론을 다시 하지 않는다. 화질 지표·박스는 전통 실행 기록을 그대로 쓰고, 새로 만드는 것은 영상(표시용 인코딩)뿐이다.
- 원본 root·전통 폴더는 읽기만 한다. PNG/MP4는 hardlink(불가하면 복사)하고 chmod·덮어쓰기를 하지 않는다.
  JSON/JSONL/CSV/HTML/MD 등 메타는 항상 새 inode로 복사(또는 새로 작성)한다. 다시 만드는 집계 파일의 원본은 source_snapshot/에 보존한다.
- 기존 영상은 다시 인코딩하지 않는다. 새 영상은 새 이름으로 임시 파일에 인코딩한 뒤 no-clobber link로만 놓는다.
- 기존 root의 verification.json·provenance.json 등 root 파일은 새 결과의 검증으로 오인되지 않게 active root에서 빼고 사본만 보존한다.
- 전통 탐지 detect_ms는 측정되지 않았으므로 null이다(모델 탐지 시간을 가정하지 않음).
- results/summary.json(완료 표시)은 모든 작업·검증이 끝난 뒤 마지막에 쓴다. 실패하면 BUILD_FAILED.txt만 남고 API는 사용 불가로 본다.
- 기존 모듈(degradation_experiment·detection_experiment)은 수정·monkeypatch하지 않고 공개 함수/상수만 재사용한다.
"""
import argparse
import copy
import hashlib
import html
import json
import math
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

import numpy as np

from . import degradation_experiment as de
from . import detection_experiment as det

SOURCE_SUITE = de.SUITE_VERSION
SUITE_VERSION = f'{de.SUITE_VERSION}+derived-traditional-v1'
DERIVED_KIND = 'derived/traditional'
TRAD_METHODS = ['gamma_05', 'clahe_lab']
TRAD_DEFS = {
    'gamma_05': {'parent': 'original', 'model': None, 'kind': 'traditional', 'algorithm': 'gamma',
                 'label': '감마 보정 γ=0.5 (전통 기법, 단독)', 'label_en': 'GAMMA 0.5 (TRADITIONAL)',
                 'condition_text': 'y = round(255·(x/255)^0.5), uint8 LUT'},
    'clahe_lab': {'parent': 'original', 'model': None, 'kind': 'traditional', 'algorithm': 'clahe',
                  'label': 'CLAHE Lab-L clip 2·tile 8×8 (전통 기법, 단독)', 'label_en': 'CLAHE LAB-L CLIP2 TILE8 (TRADITIONAL)',
                  'condition_text': 'BGR→Lab, L 채널 CLAHE clipLimit=2.0 tileGridSize=(8,8), Lab→BGR'},
}
# 전통 요약 parameters 문자열이 UI·영상 라벨과 같은 조건인지 확인하는 필수 토큰(다르면 실패).
PARAM_TOKENS = {'gamma_05': ['0.5'], 'clahe_lab': ['clipLimit=2', '8,8']}
ALL_DEFS = {**de.METHOD_DEFS, **TRAD_DEFS}
ALL_METHODS = list(ALL_DEFS)
COMPARISONS_NEW = {'compare_gamma_05.mp4': ['original', 'gamma_05'], 'compare_clahe_lab.mp4': ['original', 'clahe_lab']}
ALL_COMPARISONS = {**de.COMPARISONS, **COMPARISONS_NEW}
DET_LABELS = {'gamma_05': 'Gamma 0.5 (traditional)', 'clahe_lab': 'CLAHE Lab-L (traditional)'}
MOSAIC_NEW = 'mosaic_mid_traditional.png'
TRAD_SUMMARY_METRICS = ['psnr', 'ssim', 'lpips', 'niqe', 'brisque', 'mean_luma', 'saturation_fraction', 'algorithm_ms', 'count']
MEDIA_SUFFIXES = {'.png', '.mp4'}
TEXT_SUFFIXES = {'.json', '.jsonl', '.csv', '.html', '.md', '.txt'}
# results/ 기준: 새로 작성하는 파일(원본은 source_snapshot/results/에 보존).
REGENERATED = {'summary.json', 'summary.csv', 'frames.jsonl', 'frames.csv', 'inputs_manifest.json', 'run_metadata.json',
               'common_frame_summary.json', 'common_frame_summary.csv', 'group_summary.json', 'group_summary.csv', 'report.html',
               'detection/summary.json', 'detection/summary.csv', 'detection/frames.jsonl', 'detection/frames.csv'}
CLIP_REGENERATED = {'frames.jsonl', 'clip_meta.json'}
MARKER = 'TRADITIONAL_SUITE.json'
SNAPSHOT = 'source_snapshot'
DERIVATION = 'derivation.json'
FAILED = 'BUILD_FAILED.txt'
FRAMES_CANDIDATES = ('frames.jsonl', 'records.jsonl', 'traditional_frames.jsonl')
SUMMARY_CANDIDATES = ('summary.json', 'traditional_summary.json')
VERIFICATION_NAME = 'verification.json'
PNG_TEMPLATES = ('{clip}/{method}/f{frame:06d}.png', '{method}/{clip}/f{frame:06d}.png', 'png/{clip}/{method}/f{frame:06d}.png',
                 'frames/{clip}/{method}/f{frame:06d}.png', 'outputs/{clip}/{method}/f{frame:06d}.png')
PNG_KEYS = ('output_png', 'png', 'output_path')
TIMING_SOURCE = 'measured(traditional run: algorithm_ms = 기법 함수 호출만, 별도 실행에서 측정)'
DETECTION_SOURCE = 'traditional_records(reused, not re-run)'
CODE_FILES = ['nightdemo/traditional_demo.py', 'scripts/build_traditional_demo.py', 'nightdemo/degradation_experiment.py',
              'nightdemo/detection_experiment.py']
ROOT = Path(__file__).resolve().parents[1]
LIMITATIONS_NEW = [
    '전통 기법(감마 γ=0.5·CLAHE Lab-L)은 별도 실행에서 같은 열화 입력·같은 참조·같은 프로젝트 지표 코드로 측정한 결과를 재사용했습니다. '
    '실행 환경(스레드 설정 등)은 derivation.json에 그대로 기록했으며 시간 비교는 참고용입니다.',
    '전통 기법의 YOLO26n 박스는 전통 실행 기록의 박스를 재사용했습니다. 탐지 시간(detect_ms)은 측정되지 않아 N/A입니다. '
    '독립 재탐지 표본 검증 여부는 derivation.json의 traditional.verification에 따로 표시합니다.',
    '전통 기법은 1차/2차 반복이 아니라 열화 입력에 한 번 적용한 단독 결과입니다(전통→모델 체인 없음).',
]


class TraditionalError(RuntimeError):
    """통합을 중단해야 하는 입력·출력 오류(새 root에는 BUILD_FAILED.txt만 남고 summary.json은 쓰지 않음)."""


# ---------- 유틸 ----------

def _inside(a, b):
    return a == b or b in a.parents


def _close(a, b):
    a, b = de.finite(a), de.finite(b)
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def _mean(xs):
    return math.fsum(xs) / len(xs) if xs else None


def read_jsonl(path, what):
    out = []
    with open(path, encoding='utf-8') as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError as e:
                raise TraditionalError(f'{what} {lineno}행 JSON 오류: {e}') from None
            if not isinstance(rec, dict):
                raise TraditionalError(f'{what} {lineno}행이 JSON 객체가 아닙니다')
            out.append(rec)
    return out


def read_json(path, what):
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise TraditionalError(f'{what} 없음: {path}') from None
    except (OSError, ValueError) as e:
        raise TraditionalError(f'{what}를 읽을 수 없습니다: {type(e).__name__}: {e}') from None
    if not isinstance(data, dict):
        raise TraditionalError(f'{what}가 JSON 객체가 아닙니다')
    return data


def write_new_json(path, obj):
    """새 파일로만 쓴다(있으면 실패)."""
    with open(path, 'x', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + '\n')


def rewrite_paths(obj, prefixes, new, skip_keys=('provenance', 'derived', 'derivation')):
    """source root(또는 그 하위)를 가리키는 절대 경로 문자열을 새 root 경로로 바꾼다. provenance 계열 키는 그대로 둔다."""
    if isinstance(obj, str):
        for p in prefixes:
            if obj == p or obj.startswith(p + os.sep):
                return new + obj[len(p):]
        return obj
    if isinstance(obj, list):
        return [rewrite_paths(v, prefixes, new, skip_keys) for v in obj]
    if isinstance(obj, dict):
        return {k: (v if k in skip_keys else rewrite_paths(v, prefixes, new, skip_keys)) for k, v in obj.items()}
    return obj


def find_refs(obj, prefixes, where='', skip_keys=('provenance', 'derived', 'derivation')):
    """rewrite 후에도 source root를 가리키는 문자열 위치 목록(검증용)."""
    out = []
    if isinstance(obj, str):
        if any(obj == p or obj.startswith(p + os.sep) for p in prefixes):
            out.append(where or '<root>')
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += find_refs(v, prefixes, f'{where}[{i}]', skip_keys)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k not in skip_keys:
                out += find_refs(v, prefixes, f'{where}.{k}', skip_keys)
    return out


def _skip_name(name):
    """백업·임시·숨김 항목은 새 root에 옮기지 않는다(목록은 derivation.json에 기록)."""
    return name.startswith('.') or '.bak-' in name or name.endswith('.tmp')


def link_or_copy(src, dst, stats):
    """미디어(PNG/MP4): 새 경로에 hardlink, 불가하면 복사. 대상이 이미 있으면 실패. 권한(chmod)은 건드리지 않는다."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(dst):
        raise TraditionalError(f'이미 있는 파일을 덮어쓰지 않습니다: {dst}')
    try:
        os.link(src, dst)
        stats['hardlinked'] += 1
        return
    except FileExistsError:
        raise TraditionalError(f'이미 있는 파일을 덮어쓰지 않습니다: {dst}') from None
    except OSError:
        pass
    tmp = dst.with_name(f'.{dst.name}.{uuid.uuid4().hex[:8]}.tmp')
    shutil.copyfile(src, tmp)
    try:
        os.link(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    stats['copied_media'] += 1


def copy_meta(src, dst, prefixes, new_root):
    """메타 파일을 새 inode로 복사하면서 source root 절대 경로를 새 root로 바꾼다. 내용이 바뀌었으면 True."""
    data = src.read_bytes()
    out = data
    suffix = src.suffix.lower()
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError:
        text = None
    if text is not None and suffix == '.json':
        try:
            obj = json.loads(text)
        except ValueError:
            obj = None
        if obj is not None:
            new = rewrite_paths(obj, prefixes, new_root)
            if new != obj:
                out = (json.dumps(new, ensure_ascii=False, indent=1) + '\n').encode('utf-8')
    elif text is not None and suffix == '.jsonl':
        lines, changed = [], False
        for line in text.splitlines():
            try:
                obj = json.loads(line) if line.strip() else None
            except ValueError:
                obj = None
            if obj is None:
                lines.append(line)
                continue
            new = rewrite_paths(obj, prefixes, new_root)
            changed |= new != obj
            lines.append(json.dumps(new, ensure_ascii=False) if new != obj else line)
        if changed:
            out = ('\n'.join(lines) + '\n').encode('utf-8')
    elif text is not None and suffix in TEXT_SUFFIXES:
        new = text
        for p in prefixes:
            new = new.replace(p, new_root)
        if new != text:
            out = new.encode('utf-8')
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, 'xb') as f:
        f.write(out)
    return out != data


def copy_raw(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, 'rb') as fi, open(dst, 'xb') as fo:
        shutil.copyfileobj(fi, fo)


def source_state(paths):
    """원본 불변 확인용 상태: 메타는 SHA-256, 미디어는 (크기, mtime_ns, inode, mode)."""
    out = {}
    for p in paths:
        st = os.stat(p)
        if p.suffix.lower() in MEDIA_SUFFIXES:
            out[str(p)] = ('stat', st.st_size, st.st_mtime_ns, st.st_ino, st.st_mode)
        else:
            out[str(p)] = ('sha', de.sha256_file(p))
    return out


def walk_files(base):
    """base 아래 일반 파일(건너뛰는 이름 제외, 정렬)."""
    files = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(n for n in dirnames if not _skip_name(n))
        files += [Path(dirpath) / n for n in sorted(filenames) if not _skip_name(n)]
    return files


# ---------- 원본 root ----------

def load_source(source_root, log):
    res = source_root / 'results'
    summary = read_json(res / 'summary.json', '원본 summary.json')
    if summary.get('suite_version') != SOURCE_SUITE:
        raise TraditionalError(f'원본 suite_version {summary.get("suite_version")!r}이 {SOURCE_SUITE!r}가 아닙니다(이미 통합된 root 등)')
    if summary.get('run_status') != 'complete' or summary.get('full_suite') is not True:
        raise TraditionalError('원본 실험이 완료(full_suite) 상태가 아닙니다')
    manifest = read_json(res / 'inputs_manifest.json', '원본 inputs_manifest.json')
    run_meta = read_json(res / 'run_metadata.json', '원본 run_metadata.json')
    clips = [c for c in manifest.get('clips') or [] if isinstance(c, dict)]
    if not clips:
        raise TraditionalError('원본 manifest에 클립이 없습니다')
    by_id = {}
    for c in clips:
        cid, n = c.get('id'), c.get('frame_count')
        if not isinstance(cid, str) or cid in by_id:
            raise TraditionalError(f'원본 manifest 클립 id 오류/중복: {cid!r}')
        if not isinstance(n, int) or n <= 0 or any(len(c.get(k) or []) != n for k in ('source_frame_ids', 'timestamps', 'reference_png_sha256')):
            raise TraditionalError(f'{cid}: frame_count/source_frame_ids/timestamps/reference_png_sha256 불일치')
        if not c.get('reference_dir') or not isinstance(c.get('width'), int) or not isinstance(c.get('height'), int):
            raise TraditionalError(f'{cid}: reference_dir/width/height 없음')
        by_id[cid] = c
    sizes = {(c['height'], c['width']) for c in clips}
    if len(sizes) != 1:
        raise TraditionalError(f'원본 클립 해상도가 하나가 아닙니다: {sorted(sizes)}')
    frames_path = res / 'frames.jsonl'
    frames_sha = de.sha256_file(frames_path)
    records = read_jsonl(frames_path, '원본 frames.jsonl')
    index = {}
    for r in records:
        key = (r.get('clip_id'), r.get('method'), r.get('frame_id'))
        if key[0] not in by_id:
            raise TraditionalError(f'원본 frames.jsonl: manifest에 없는 clip_id {key[0]!r}')
        if key[1] in TRAD_DEFS:
            raise TraditionalError(f'원본에 이미 전통 방식 {key[1]} 기록이 있습니다')
        if key in index:
            raise TraditionalError(f'원본 frames.jsonl 중복 {key}')
        index[key] = r
    expected = {(cid, m, i) for cid, c in by_id.items() for m in de.METHODS for i in range(c['frame_count'])}
    if set(index) != expected:
        miss, extra = expected - set(index), set(index) - expected
        raise TraditionalError(f'원본 frames.jsonl 구성 불일치(누락 {len(miss)}·초과 {len(extra)}): {sorted(miss or extra, key=str)[:3]}')
    manifest_sha = de.sha256_file(res / 'inputs_manifest.json')
    det_dir = res / det.OUT_DIR
    det_summary = read_json(det_dir / 'summary.json', '원본 detection/summary.json')
    if det_summary.get('status') != 'complete':
        raise TraditionalError('원본 탐지 결과가 완료 상태가 아닙니다')
    if det_summary.get('source_frames_sha256') != frames_sha or det_summary.get('source_manifest_sha256') != manifest_sha:
        raise TraditionalError('원본 탐지 요약이 원본 frames.jsonl/inputs_manifest.json과 맞지 않습니다(오래된 탐지)')
    if set(det_summary.get('clips') or {}) != set(by_id):
        raise TraditionalError('원본 탐지 요약의 클립 구성이 manifest와 다릅니다')
    det_records = read_jsonl(det_dir / 'frames.jsonl', '원본 detection/frames.jsonl')
    if len(det_records) != det_summary.get('total_frames'):
        raise TraditionalError(f'원본 탐지 기록 수 {len(det_records)} ≠ total_frames {det_summary.get("total_frames")}')
    det_keys = set()
    for r in det_records:
        key = (r.get('clip_id'), r.get('method'), r.get('frame_id'))
        if key in det_keys:
            raise TraditionalError(f'원본 탐지 기록 중복 {key}')
        det_keys.add(key)
    log(f'원본 확인: 클립 {len(clips)} · 화질 기록 {len(records)} · 탐지 기록 {len(det_records)}')
    return {'res': res, 'summary': summary, 'manifest': manifest, 'run_meta': run_meta, 'clips': clips, 'by_id': by_id,
            'records': records, 'index': index, 'frames_sha': frames_sha, 'manifest_sha': manifest_sha,
            'det_summary': det_summary, 'det_records': det_records, 'det_keys': det_keys,
            'summary_sha': de.sha256_file(res / 'summary.json'), 'det_summary_sha': de.sha256_file(det_dir / 'summary.json'),
            'det_frames_sha': de.sha256_file(det_dir / 'frames.jsonl'), 'hw': sizes.pop()}


# ---------- 전통 결과 ----------

def pick_file(base, explicit, candidates, what):
    if explicit:
        p = Path(explicit)
        p = p if p.is_absolute() else base / p
        if not p.is_file():
            raise TraditionalError(f'{what} 없음: {p}')
        return p.resolve()
    found = [base / n for n in candidates if (base / n).is_file()]
    if len(found) != 1:
        raise TraditionalError(f'{what}를 하나로 정할 수 없습니다(후보 {list(candidates)} 중 {len(found)}개 존재). 옵션으로 지정하세요')
    return found[0].resolve()


def png_locator(trad_dir, records, template):
    """기록의 PNG 경로 규칙: 기록 필드(output_png 등) 또는 템플릿. 첫 기록으로 하나의 규칙만 맞는지 확인한다."""
    first = records[0]
    clip, method, frame = first['_clip'], first['method'], first['frame_id']
    key = next((k for k in PNG_KEYS if isinstance(first.get(k), str) and first.get(k)), None)
    if template is None and key is not None:
        def locate(r):
            v = r.get(key)
            if not isinstance(v, str) or not v:
                raise TraditionalError(f'{r["_clip"]}/{r["method"]}/{r["frame_id"]}: {key} 없음')
            return v
        return locate, f'record.{key}'
    if template is None:
        hits = [t for t in PNG_TEMPLATES if (trad_dir / t.format(clip=clip, method=method, frame=frame)).is_file()]
        if len(hits) != 1:
            raise TraditionalError(f'전통 PNG 위치 규칙을 하나로 정할 수 없습니다(맞는 규칙 {hits}). --png-template로 지정하세요')
        template = hits[0]
    return (lambda r, t=template: t.format(clip=r['_clip'], method=r['method'], frame=r['frame_id'])), template


def load_traditional(src, trad_dir, *, frames_file=None, summary_file=None, png_template=None, log=print):
    """전통 요약·기록·PNG를 검증한다. PNG는 배열 해시만 확인하고 메모리에 쌓지 않는다."""
    summary_path = pick_file(trad_dir, summary_file, SUMMARY_CANDIDATES, '전통 요약 JSON')
    frames_path = pick_file(trad_dir, frames_file, FRAMES_CANDIDATES, '전통 프레임 기록 JSONL')
    summary = read_json(summary_path, '전통 요약')
    if summary.get('status') != 'complete':
        raise TraditionalError(f'전통 요약 status가 complete가 아닙니다: {summary.get("status")!r}')
    if summary.get('source_frames_sha256') != src['frames_sha']:
        raise TraditionalError('전통 요약 source_frames_sha256이 원본 frames.jsonl 해시와 다릅니다(다른 입력으로 측정)')
    params = summary.get('parameters') or {}
    for m, tokens in PARAM_TOKENS.items():
        text = params.get(m)
        if not isinstance(text, str) or not all(t in text.replace(' ', '') for t in tokens):
            raise TraditionalError(f'전통 요약 parameters.{m}가 기대 조건({tokens})과 다릅니다: {text!r}')
    raw = read_jsonl(frames_path, '전통 기록')
    if summary.get('rows') is not None and summary.get('rows') != len(raw):
        raise TraditionalError(f'전통 기록 수 {len(raw)} ≠ 요약 rows {summary.get("rows")}')
    by_id, h, w = src['by_id'], *src['hw']
    seen = {}
    for lineno, r in enumerate(raw, start=1):
        cid = r.get('clip_id', r.get('clip'))
        m, fid = r.get('method'), r.get('frame_id')
        where = f'전통 기록 {lineno}행 {cid}/{m}/{fid}'
        if cid not in by_id:
            raise TraditionalError(f'{where}: 원본 manifest에 없는 클립')
        if m not in TRAD_DEFS:
            raise TraditionalError(f'{where}: 알 수 없는 방식(허용 {TRAD_METHODS})')
        c = by_id[cid]
        if isinstance(fid, bool) or not isinstance(fid, int) or not 0 <= fid < c['frame_count']:
            raise TraditionalError(f'{where}: frame_id 범위 오류')
        if (cid, m, fid) in seen:
            raise TraditionalError(f'{where}: 중복 프레임')
        if r.get('condition') is not None and r['condition'] != c.get('condition'):
            raise TraditionalError(f'{where}: condition {r["condition"]!r} ≠ 원본 {c.get("condition")!r}')
        if r.get('source') is not None and r['source'] != c.get('source_clip_id'):
            raise TraditionalError(f'{where}: source {r["source"]!r} ≠ 원본 {c.get("source_clip_id")!r}')
        orig = src['index'][(cid, 'original', fid)]
        if r.get('input_sha256') != orig['output_sha256']:
            raise TraditionalError(f'{where}: input_sha256이 원본 열화 입력 output_sha256과 다릅니다')
        ts = de.finite(r.get('timestamp'))
        if ts is None or abs(ts - float(orig['timestamp'])) > 1e-9:
            raise TraditionalError(f'{where}: timestamp {r.get("timestamp")!r} ≠ 원본 {orig["timestamp"]!r}')
        if not isinstance(r.get('output_sha256'), str) or not det.SHA_RE.fullmatch(r['output_sha256']):
            raise TraditionalError(f'{where}: output_sha256 형식 오류')
        ms = de.finite(r.get('algorithm_ms'))
        if ms is None or ms < 0:
            raise TraditionalError(f'{where}: algorithm_ms가 유한한 0 이상 값이 아닙니다')
        boxes = det.normalize_boxes(r.get('boxes'), where)
        if r.get('count') != len(boxes):
            raise TraditionalError(f'{where}: count {r.get("count")!r} ≠ 박스 {len(boxes)}개')
        seen[(cid, m, fid)] = {**r, '_clip': cid, '_boxes': boxes, '_ms': ms}
    expected = {(cid, m, i) for cid, c in by_id.items() for m in TRAD_METHODS for i in range(c['frame_count'])}
    if set(seen) != expected:
        miss = sorted(expected - set(seen), key=str)
        raise TraditionalError(f'전통 기록 누락 {len(miss)}개: {miss[:5]}')
    records = [seen[k] for k in sorted(seen, key=lambda k: ([c['id'] for c in src['clips']].index(k[0]), TRAD_METHODS.index(k[1]), k[2]))]
    locate, rule = png_locator(trad_dir, records, png_template)
    root = trad_dir.resolve()
    for r in records:
        rel = locate(r)
        p = (trad_dir / rel).resolve()
        if Path(rel).is_absolute() or root not in p.parents:
            raise TraditionalError(f'{r["_clip"]}/{r["method"]}/{r["frame_id"]}: PNG 경로가 전통 폴더 밖입니다: {rel!r}')
        try:
            img = de.read_png(p, (h, w))
        except (OSError, ValueError) as e:
            raise TraditionalError(f'{r["_clip"]}/{r["method"]}/{r["frame_id"]}: {e}') from None
        if img.dtype != np.uint8 or de.array_sha256(img) != r['output_sha256']:
            raise TraditionalError(f'{r["_clip"]}/{r["method"]}/{r["frame_id"]}: PNG 배열 해시가 output_sha256과 다릅니다')
        r['_png'], r['_png_sha256'] = p, de.sha256_file(p)
    check_summary_means(summary, records, src)
    ver_path = trad_dir / VERIFICATION_NAME
    if ver_path.is_file():
        ver_raw = read_json(ver_path, '전통 verification.json')
        verification = {'status': 'independent_verification_present', 'path': str(ver_path), 'sha256': de.sha256_file(ver_path),
                        'content': ver_raw}
    else:
        verification = {'status': 'reused_unverified_config', 'path': None, 'sha256': None,
                        'note': '독립 재탐지 표본 검증 파일(traditional/verification.json)이 아직 없습니다. 박스는 전통 실행 기록을 그대로 재사용했습니다.'}
    log(f'전통 확인: 기록 {len(records)} · PNG 규칙 {rule} · 검증 {verification["status"]}')
    return {'summary': summary, 'records': records, 'summary_path': summary_path, 'frames_path': frames_path,
            'summary_sha': de.sha256_file(summary_path), 'frames_sha': de.sha256_file(frames_path), 'png_rule': rule,
            'verification': verification}


def check_summary_means(summary, records, src):
    """전통 요약의 클립·macro 평균이 프레임 기록 평균과 같은지(유한값만, 상대 1e-9)."""
    by = {}
    for r in records:
        by.setdefault((r['_clip'], r['method']), []).append(r)
    clips = summary.get('clips') or {}
    if set(clips) != set(src['by_id']):
        raise TraditionalError(f'전통 요약 clips가 원본 클립과 다릅니다(차이 {sorted(set(clips) ^ set(src["by_id"]))[:3]})')
    clip_means = {m: {k: [] for k in TRAD_SUMMARY_METRICS} for m in TRAD_METHODS}
    for cid in src['by_id']:
        for m in TRAD_METHODS:
            want = (clips.get(cid) or {}).get(m)
            if not isinstance(want, dict):
                raise TraditionalError(f'전통 요약 {cid}/{m} 없음')
            recs = by[(cid, m)]
            for k in TRAD_SUMMARY_METRICS:
                vals = [v for r in recs if (v := de.finite(r.get(k))) is not None]
                got = _mean(vals)
                if k in want and not _close(want[k], got):
                    raise TraditionalError(f'전통 요약 평균 불일치 {cid}/{m}/{k}: 요약 {want[k]!r} ≠ 기록 평균 {got!r}')
                if got is not None:
                    clip_means[m][k].append(got)
    for m, ks in (summary.get('macro') or {}).items():
        if m not in TRAD_DEFS or not isinstance(ks, dict):
            continue
        for k, v in ks.items():
            if k in clip_means[m] and not _close(v, _mean(clip_means[m][k])):
                raise TraditionalError(f'전통 요약 macro 불일치 {m}/{k}: {v!r} ≠ {_mean(clip_means[m][k])!r}')


# ---------- 기록·요약 ----------

def quality_record(t, clip, orig):
    """전통 기록 1행 → 기존 frames.jsonl 계약(FRAME_FIELDS)의 행. parent=original, cumulative = 원본 누적(0) + algorithm_ms."""
    m, i = t['method'], t['frame_id']
    rec = {'clip_id': clip['id'], 'source_clip_id': clip.get('source_clip_id'), 'condition': clip.get('condition'), 'method': m,
           'frame_id': i, 'source_frame_id': orig.get('source_frame_id'), 'timestamp': orig['timestamp'], 'parent_method': 'original',
           'chain': [m], 'input_sha256': t['input_sha256'], 'parent_output_sha256': orig['output_sha256'],
           'output_sha256': t['output_sha256'], 'enhance_ms': t['_ms'], 'step_ms': t['_ms'],
           'cumulative_ms': float(orig.get('cumulative_ms') or 0.0) + t['_ms'], 'timing_source': TIMING_SOURCE}
    for k in de.QUALITY + de.DIAGNOSTICS:
        rec[k] = de.finite(t.get(k))
    pem = t.get('psnr_exact_match')
    rec['psnr_exact_match'] = pem if isinstance(pem, bool) else None
    rec.update(output_png=f'{clip["id"]}/{m}/{de.frame_name(i)}', native_png=None, native_shape=None, native_output_sha256=None,
               errors=dict(t.get('errors') or {}), result_source='traditional_reused')
    return rec


def summarize_traditional(clip, method, recs, orig_recs, params):
    """summary.json clips[cid].methods[method] 항목(기존 summarize_clip과 같은 구조, Δ이전 없음)."""
    d = TRAD_DEFS[method]
    out = {}
    orig_out = {r['frame_id']: r['output_sha256'] for r in orig_recs}
    for metric in de.SUMMARY_METRICS:
        vals = de.metric_map(recs, metric)
        mean, std = de.mean_std(list(vals.values()))
        delta, dn = de.paired_delta(vals, de.metric_map(orig_recs, metric))
        out[metric] = {'mean': mean, 'std': std, 'valid': len(vals), 'total': clip['frame_count'], 'delta_original': delta,
                       'delta_original_n': dn, 'delta_previous': None, 'delta_previous_n': 0}
    return {'status': 'ok', 'reason': None, 'parent': 'original', 'previous': None, 'model': None, 'kind': d['kind'],
            'chain': [method], 'label': d['label'], 'label_en': d['label_en'], 'parameters': params.get(method),
            'metrics': out, 'frames': len(recs), 'exact_matches': sum(1 for r in recs if r.get('psnr_exact_match') is True),
            'identical_to_parent': sum(1 for r in recs if orig_out.get(r['frame_id']) == r['output_sha256'])}


def build_common_all(records):
    """기존 build_common과 같은 규칙을 12방식으로: 지표별 모든 방식 유한값 frame_id 교집합, 동점이면 모두 best, 값 없으면 N/A."""
    by = {}
    for r in records:
        by.setdefault(r['clip_id'], {}).setdefault(r['method'], {})[r['frame_id']] = r
    out = {'definition': '지표별로 해당 클립의 모든 방식(열화 입력·단일 1차/2차·교차 체인·SR 보조·전통 기법 감마/CLAHE)의 유한값 frame_id 교집합. '
                         '모든 행이 같은 프레임으로 계산됨. 깨끗한 참조 자체는 비교 대상 아님.', 'clips': {}}
    flat = []
    for cid, methods in by.items():
        result = {}
        for metric in de.QUALITY:
            maps = {m: {i: v for i, r in rs.items() if (v := de.finite(r.get(metric))) is not None} for m, rs in methods.items()}
            ids = sorted(set.intersection(*(set(x) for x in maps.values()))) if maps else []
            stats = {}
            for m in [x for x in ALL_METHODS if x in methods]:
                mean, std = de.mean_std([maps[m][i] for i in ids])
                delta = math.fsum(maps[m][i] - maps['original'][i] for i in ids) / len(ids) if ids and 'original' in maps else None
                stats[m] = {'mean': mean, 'std': std, 'common_n': len(ids), 'delta_original': delta,
                            'available_n': len(maps[m]), 'total': len(methods[m]), 'best': False}
            valid = [s['mean'] for s in stats.values() if s['mean'] is not None]
            best = (max(valid) if de.HIGHER_BETTER[metric] else min(valid)) if valid else None
            for m, s in stats.items():
                s['best'] = best is not None and s['mean'] == best
                flat.append({'clip_id': cid, 'method': m, 'metric': metric, **s})
            result[metric] = {'common_frame_ids': ids, 'common_n': len(ids), 'methods': stats}
        out['clips'][cid] = result
    return out, flat


def group_all(clip_summaries):
    """기존 group_by_condition과 같은 규칙(조건별 소스 클립 macro 평균)을 12방식으로."""
    groups = {}
    for cond in de.CONDITIONS:
        ids = [cid for cid, s in clip_summaries.items() if s['condition'] == cond['key']]
        g = {'label': cond['label'], 'clips': ids, 'methods': {}}
        for method in ALL_METHODS:
            ms = {}
            for metric in de.SUMMARY_METRICS:
                entries = [((clip_summaries[cid]['methods'].get(method) or {}).get('metrics') or {}).get(metric) or {} for cid in ids]
                means = [e['mean'] for e in entries if de.finite(e.get('mean')) is not None]
                deltas = [e['delta_original'] for e in entries if de.finite(e.get('delta_original')) is not None]
                ms[metric] = {'macro_mean': de.mean_std(means)[0], 'n_clips_valid': len(means), 'n_clips_total': len(ids),
                              'macro_delta_original': de.mean_std(deltas)[0], 'n_clips_delta_original': len(deltas)}
            g['methods'][method] = {'metrics': ms}
        groups[cond['key']] = g
    return {'definition': '열화 조건별로 소스 클립(주간 11·12) 평균을 단순 평균(클립 동일 가중 macro). Δ원본 = 클립별 공통 프레임 Δ의 macro 평균. '
                          '전통 기법(감마·CLAHE)도 같은 규칙.', 'groups': groups}


# ---------- 탐지 ----------

def detection_record(t, clip, orig):
    boxes = t['_boxes']
    confs = [b['confidence'] for b in boxes]
    return {'clip_id': clip['id'], 'method': t['method'], 'frame_id': t['frame_id'], 'source_frame_id': orig.get('source_frame_id'),
            'timestamp': orig['timestamp'], 'input_png': f'results/{clip["id"]}/{t["method"]}/{de.frame_name(t["frame_id"])}',
            'input_sha256': t['output_sha256'], 'boxes': boxes, 'detection_count': len(boxes),
            'mean_confidence': sum(confs) / len(confs) if confs else None, 'detect_ms': None, 'detection_source': DETECTION_SOURCE}


def detection_stats(recs):
    """det.method_stats를 측정값이 있는 필드에만 쓰고, detect_ms는 유한값만으로 따로 계산(없으면 None)."""
    base = det.method_stats([{**r, 'detect_ms': 0.0} for r in recs])
    ms = [v for r in recs if (v := de.finite(r.get('detect_ms'))) is not None]
    base.update(detect_ms_mean=det._mean(ms), detect_ms_std=det._std(ms), detect_ms_valid=len(ms))
    return base


def det_label(method, reference_type):
    """영상 라벨: 전통 방식은 이 모듈의 이름, 나머지는 기존 detection_experiment.method_label."""
    return DET_LABELS.get(method) or det.method_label(method, reference_type)


def render_det_panel(fr, rec, width, height, reference_type):
    """det.render_panel과 같은 배치(박스·상단 라벨·하단 프레임 스탬프)에 전통 방식 라벨을 쓴다. 원본 배열 해시를 전후로 확인."""
    arr, h = det.load_frame(fr, width, height)
    if rec['input_sha256'] != h:
        raise TraditionalError(f'영상 생성 중 입력 해시가 탐지 기록과 다릅니다: {fr.clip_id}/{fr.method}/frame {fr.frame_id}')
    img = det.draw_boxes(arr, rec['boxes'])
    if det.array_sha256(arr) != h:
        raise TraditionalError(f'박스 그리기 중 원본 배열이 바뀌었습니다: {fr.clip_id}/{fr.method}/frame {fr.frame_id}')
    ref = fr.method == det.REFERENCE
    det._put_banner(img, f'{det_label(fr.method, reference_type)} + {det.DETECTOR_NAME}', (0, 22), (20, 90, 200) if ref else (0, 0, 0))
    ts = rec['timestamp']
    stamp = f'frame {fr.frame_id}' + (f'  t={ts:.3f}s' if isinstance(ts, (int, float)) and math.isfinite(ts) else '')
    det._put_banner(img, stamp, (0, height), (0, 0, 0), scale=0.45)
    return img


# ---------- 영상 ----------

def encode_new(path, width, height, fps, frames, writer_factory):
    """새 파일로만 인코딩: 임시 이름에 쓰고 닫은 뒤 no-clobber link로 놓는다(기존 파일·hardlink 원본을 건드리지 않음)."""
    if os.path.lexists(path):
        raise TraditionalError(f'이미 있는 영상을 덮어쓰지 않습니다: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{uuid.uuid4().hex[:8]}.{path.name}.tmp.mp4')
    writer = writer_factory(tmp, width, height, fps)
    count = 0
    try:
        for f in frames:
            writer.write(f)
            count += 1
        writer.close()
    except BaseException:
        writer.abort()
        tmp.unlink(missing_ok=True)
        raise
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return {'frames': count, 'fps': fps, 'width': width, 'height': height, 'codec': det.ENCODER['codec'],
            'pix_fmt': det.ENCODER['pix_fmt'], 'crf': det.ENCODER['crf']}


def quality_videos(clip, res, writer_factory, expected, log):
    """전통 방식 display.mp4(라벨 없음)·compare_*.mp4(열화 입력·기법·참조 3패널, 기존 라벨 배치)·중간 프레임 모자이크(PNG)."""
    cid, n, w, h, fps = clip['id'], clip['frame_count'], clip['width'], clip['height'], float(clip['fps'])
    hw, ref_dir = (h, w), Path(clip['reference_dir'])

    def load(m, i):
        p = ref_dir / de.frame_name(i) if m == de.REFERENCE else res / cid / m / de.frame_name(i)
        img = de.read_png(p, hw)
        if de.array_sha256(img) != expected[(m, i)]:
            raise TraditionalError(f'{cid}/{m}/frame {i}: 영상용 PNG 배열 해시가 기록과 다릅니다')
        return img

    def label(m):
        return TRAD_DEFS[m]['label_en'] if m in TRAD_DEFS else de.panel_label(m, clip)

    def color(m):
        return (0, 255, 255) if m in (de.REFERENCE, 'original') else (255, 255, 255)

    videos = {}
    for m in TRAD_METHODS:
        videos[f'{cid}/{m}/display.mp4'] = {**encode_new(res / cid / m / 'display.mp4', w, h, fps, (load(m, i) for i in range(n)),
                                                         writer_factory), 'methods': [m]}
    for name, methods in COMPARISONS_NEW.items():
        ms = methods + [de.REFERENCE]
        rows, cols = det.grid_shape(len(ms))

        def frames(ms=ms, cols=cols):
            for i in range(n):
                sub = f'frame {i}  src {clip["source_frame_ids"][i]}  t={clip["timestamps"][i]:.3f}s'
                yield de.tile([de.draw_label(load(m, i), label(m), sub, color(m)) for m in ms], cols)
        videos[f'{cid}/{name}'] = {**encode_new(res / cid / name, cols * w, rows * h, fps, frames(), writer_factory), 'methods': ms}
        log(f'  {cid} 영상 {name}')
    mid = n // 2
    ms = ['original', *TRAD_METHODS, de.REFERENCE]
    panels = [de.draw_label(load(m, mid), label(m), f'frame {mid}  t={clip["timestamps"][mid]:.3f}s', color(m)) for m in ms]
    de.write_png(res / cid / MOSAIC_NEW, de.tile(panels, len(ms)))
    videos[f'{cid}/{MOSAIC_NEW}'] = {'frame_id': mid, 'methods': ms}
    return videos


def detection_videos(info, plan, recs_by_key, det_dir, writer_factory, log):
    """전통 방식 박스 display.mp4와 compare_*.mp4(열화 입력·기법·참조). 저장된 박스로 그리며 YOLO를 다시 돌리지 않는다."""
    cid, w, h, n = info['id'], info['width'], info['height'], info['frame_count']
    jobs = [(f'{cid}/{m}/display.mp4', [m]) for m in TRAD_METHODS]
    jobs += [(f'{cid}/{name}', ms + [det.REFERENCE]) for name, ms in COMPARISONS_NEW.items()]
    out = []
    for rel, methods in jobs:
        for m in methods:
            if len(plan['frames'].get((cid, m)) or []) != n or len(recs_by_key.get((cid, m)) or []) != n:
                raise TraditionalError(f'{cid}/{m}: 영상용 프레임/탐지 기록이 {n}개가 아닙니다')
        rows, cols = det.grid_shape(len(methods))

        def frames(methods=methods):
            for i in range(n):
                panels = [render_det_panel(plan['frames'][(cid, m)][i], recs_by_key[(cid, m)][i], w, h, info['reference_type'])
                          for m in methods]
                yield det.compose(panels, w, h)
        meta = encode_new(det_dir / rel, cols * w, rows * h, info['fps'], frames(), writer_factory)
        out.append({'path': rel, 'frames': meta['frames'], 'fps': meta['fps'], 'width': meta['width'], 'height': meta['height'],
                    'methods': methods})
        log(f'  탐지 영상 {rel}')
    return out


# ---------- 보고서 ----------

def _fmt(v, digits=3):
    return 'N/A' if de.finite(v) is None else f'{v:.{digits}f}'


def build_report(path, summary, group, traditional):
    """12방식 정적 보고서(스크립트 없음). 기존 root 보고서는 건드리지 않는다."""
    e = html.escape
    label = {m: d['label'] for m, d in ALL_DEFS.items()}
    parts = ['<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>합성 화질 열화 · 모델/전통 기법 비교 보고서</title>',
             '<style>body{font:14px/1.45 sans-serif;margin:16px;background:#14161a;color:#e6e8eb}table{border-collapse:collapse;margin:6px 0 14px}'
             'th,td{border:1px solid #343a44;padding:3px 8px;text-align:right}th:first-child,td:first-child{text-align:left}'
             'a{color:#7fb2ff}.note{color:#9aa3ae;font-size:12px}.trad td:first-child{color:#ffd27f}</style></head><body>',
             '<h1>합성 화질 열화 7종 × 학습 모델 체인 + 전통 기법(감마·CLAHE) 비교</h1>',
             f'<p class="note">suite {e(summary["suite_version"])} ({e(DERIVED_KIND)}) · 생성 {e(summary["generated_at"])} · 범위 {e(summary["scope"])} · '
             f'전체 suite 완료 {e(str(summary["full_suite"]))} · 원본 suite {e(SOURCE_SUITE)}</p>',
             '<h2>전통 기법 조건</h2><table><tr><th>방식</th><th>조건(전통 실행 기록)</th></tr>']
    for m in TRAD_METHODS:
        parts.append(f'<tr><td>{e(label[m])} ({e(m)})</td><td>{e(str((traditional.get("parameters") or {}).get(m)))}</td></tr>')
    parts.append(f'</table><p class="note">전통 탐지 박스 검증 상태: {e(traditional["verification"]["status"])}. '
                 f'전통 실행 환경: {e(json.dumps(traditional.get("environment"), ensure_ascii=False))}</p><h2>한계</h2><ul>')
    parts += [f'<li>{e(x)}</li>' for x in summary['limitations']] + ['</ul><h2>열화 조건</h2><table><tr><th>조건</th><th>연산</th><th>설명</th></tr>']
    parts += [f'<tr><td>{e(c["label"])} ({e(c["key"])})</td><td>{e(c["operation"])}</td><td>{e(c["description"])}</td></tr>' for c in de.CONDITIONS]
    parts.append('</table><h2>조건별 macro 평균 (소스 2개)</h2>')
    cols = de.QUALITY + ['cumulative_ms']
    for g in group['groups'].values():
        if not g['clips']:
            continue
        parts.append(f'<h3>{e(g["label"])}</h3><table><tr><th>방식</th>' + ''.join(f'<th>{e(m)}</th>' for m in cols) + '</tr>')
        for method, me in g['methods'].items():
            cls = ' class="trad"' if method in TRAD_DEFS else ''
            parts.append(f'<tr{cls}><td>{e(label.get(method, method))}</td>' +
                         ''.join(f'<td>{_fmt(me["metrics"][k]["macro_mean"])} <span class="note">n={me["metrics"][k]["n_clips_valid"]}/'
                                 f'{me["metrics"][k]["n_clips_total"]}</span></td>' for k in cols) + '</tr>')
        parts.append('</table>')
    parts.append('<h2>클립별 평균 (mean ± std, 전체 유효 프레임 · Δ원본은 같은 frame_id 쌍)</h2>')
    for cid, cs in summary['clips'].items():
        parts.append(f'<h3>{e(cs["title"])} <span class="note">({e(cid)})</span></h3><table><tr><th>방식</th><th>상태</th>' +
                     ''.join(f'<th>{e(m)}</th>' for m in de.SUMMARY_METRICS) + '</tr>')
        for method, ms in cs['methods'].items():
            mm = ms.get('metrics') or {}
            cells = []
            for k in de.SUMMARY_METRICS:
                x = mm.get(k) or {}
                sub = f'{x.get("valid", "?")}/{x.get("total", "?")}'
                if de.finite(x.get('delta_original')) is not None:
                    sub += f' · Δ원본 {x["delta_original"]:+.3f} (n={x.get("delta_original_n")})'
                cells.append(f'<td>{_fmt(x.get("mean"))} ± {_fmt(x.get("std"))} <span class="note">{e(sub)}</span></td>')
            cls = ' class="trad"' if method in TRAD_DEFS else ''
            parts.append(f'<tr{cls}><td>{e(ms.get("label") or method)}</td><td>{e(str(ms.get("status")))}</td>{"".join(cells)}</tr>')
        parts.append('</table><p>' + ' · '.join(f'<a href="{e(cid)}/{e(name)}">{e(name)}</a>' for name in ALL_COMPARISONS) +
                     f' · <a href="{e(cid)}/mosaic_mid.png">mosaic_mid.png</a> · <a href="{e(cid)}/{MOSAIC_NEW}">{MOSAIC_NEW}</a></p>')
    parts.append('<p class="note">시간: 모델 step_ms = 모델 호출만(IQA·저장 제외), 전통 기법 = 전통 실행의 algorithm_ms(별도 실행). '
                 'cumulative_ms = 부모 누적 측정값 + 자기 단계. 탐지 통계는 detection/summary.csv 참고(정답 GT 없음, 정확도 아님, 전통 detect_ms는 미측정 N/A).</p>'
                 '</body></html>')
    with open(path, 'x', encoding='utf-8') as f:
        f.write('\n'.join(parts))


# ---------- 진입점 ----------

def build(source_root, traditional_dir, output_root, *, writer_factory=None, frames_file=None, summary_file=None, png_template=None,
          argv=None, log=print):
    """새 root를 만든다. 반환: 최종 summary dict. 실패하면 TraditionalError 등을 던지고 새 root에 BUILD_FAILED.txt를 남긴다."""
    source_arg, out_arg = Path(source_root), Path(output_root)
    source_root, trad_dir, out_root = source_arg.resolve(), Path(traditional_dir).resolve(), out_arg.absolute().resolve()
    if not (source_root / 'results').is_dir():
        raise TraditionalError(f'원본 root에 results/가 없습니다: {source_root}')
    if not trad_dir.is_dir():
        raise TraditionalError(f'전통 결과 폴더가 없습니다: {trad_dir}')
    for a, b, what in ((out_root, source_root, '원본 root'), (out_root, trad_dir, '전통 폴더')):
        if _inside(a, b) or _inside(b, a):
            raise TraditionalError(f'--output이 {what}와 겹칩니다(원본 보호): {out_root}')
    if os.path.lexists(out_root):
        raise TraditionalError(f'--output이 이미 있습니다(기존 출력 덮어쓰기 금지, 새 경로만 허용): {out_root}')
    writer_factory = writer_factory or det.FfmpegWriter
    if writer_factory is det.FfmpegWriter and not shutil.which('ffmpeg'):
        raise TraditionalError('ffmpeg를 찾을 수 없습니다(PATH)')

    src = load_source(source_root, log)
    trad = load_traditional(src, trad_dir, frames_file=frames_file, summary_file=summary_file, png_template=png_template, log=log)
    src_files = walk_files(src['res']) + [p for p in sorted(source_root.iterdir()) if p.is_file() and not _skip_name(p.name)]
    trad_files = [trad['summary_path'], trad['frames_path']] + [r['_png'] for r in trad['records']]
    before = source_state(src_files + trad_files)

    out_root.mkdir(parents=True)
    started = de.now_iso()
    write_new_json(out_root / MARKER, {'suite_version': SUITE_VERSION, 'kind': DERIVED_KIND, 'status': 'building', 'created_at': started,
                                       'source_experiment': str(source_root), 'traditional_dir': str(trad_dir)})
    try:
        summary = _build_into(src, trad, source_root, source_arg, trad_dir, out_root, writer_factory, before, src_files + trad_files,
                              started, argv, log)
    except BaseException as e:
        try:
            (out_root / FAILED).write_text(f'{de._err(e)}\n이 폴더는 미완료입니다(results/summary.json 없음). 새 경로로 다시 실행하세요.\n',
                                           encoding='utf-8')
            m = out_root / MARKER
            data = json.loads(m.read_text(encoding='utf-8'))
            de.write_json(m, {**data, 'status': 'failed', 'error': de._err(e), 'failed_at': de.now_iso()})
        except OSError:
            pass
        raise
    return summary


def _build_into(src, trad, source_root, source_arg, trad_dir, out_root, writer_factory, before, watched, started, argv, log):
    res, snap = out_root / 'results', out_root / SNAPSHOT
    prefixes = sorted({str(source_root), str(source_arg.absolute())}, key=len, reverse=True)
    new_root = str(out_root)
    clip_ids = [c['id'] for c in src['clips']]
    stats = {'hardlinked': 0, 'copied_media': 0, 'meta_copied': 0, 'meta_rewritten': [], 'regenerated': [], 'skipped': [],
             'root_files_snapshot': [], 'root_dirs_not_copied': []}

    # 1) 원본 results 트리: 미디어 link, 메타 복사(경로 재기록), 다시 만들 집계 파일은 snapshot에만
    log('원본 results 복사(미디어 hardlink, 메타 복사)')
    for dirpath, dirnames, filenames in os.walk(src['res']):
        d = Path(dirpath)
        rel_dir = d.relative_to(src['res'])
        keep = []
        for n in sorted(dirnames):
            (stats['skipped'].append((rel_dir / n).as_posix() + '/') if _skip_name(n) else keep.append(n))
        dirnames[:] = keep
        for n in sorted(filenames):
            rel = (rel_dir / n).as_posix()
            if _skip_name(n):
                stats['skipped'].append(rel)
                continue
            s = d / n
            if s.is_symlink() and not _inside(s.resolve(), source_root):
                raise TraditionalError(f'원본 results 안 symlink가 root 밖을 가리킵니다: {rel}')
            parts = rel.split('/')
            regenerated = rel in REGENERATED or (len(parts) == 2 and parts[0] in clip_ids and parts[1] in CLIP_REGENERATED)
            if s.suffix.lower() in MEDIA_SUFFIXES:
                link_or_copy(s, res / rel, stats)
            elif regenerated:
                copy_raw(s, snap / 'results' / rel)
                stats['regenerated'].append(rel)
            else:
                if copy_meta(s, res / rel, prefixes, new_root):
                    copy_raw(s, snap / 'results' / rel)
                    stats['meta_rewritten'].append(rel)
                stats['meta_copied'] += 1
    for p in sorted(source_root.iterdir()):
        if p.name == 'results' or _skip_name(p.name):
            continue
        if p.is_file():
            copy_raw(p, snap / 'root' / p.name)   # verification.json·provenance.json 등은 active root에서 제외
            stats['root_files_snapshot'].append(p.name)
        else:
            stats['root_dirs_not_copied'].append(p.name)

    # 2) 전통 PNG 배치
    log('전통 PNG 배치')
    for t in trad['records']:
        dst = res / t['_clip'] / t['method'] / de.frame_name(t['frame_id'])
        link_or_copy(t['_png'], dst, stats)
        if de.sha256_file(dst) != t['_png_sha256']:
            raise TraditionalError(f'{dst}: 배치 후 PNG 파일 해시 불일치')

    # 3) 화질 기록·manifest
    by_id, index = src['by_id'], src['index']
    new_q = [quality_record(t, by_id[t['_clip']], index[(t['_clip'], 'original', t['frame_id'])]) for t in trad['records']]
    all_records = src['records'] + new_q
    problems = de.verify_chain(all_records)
    if problems:
        raise TraditionalError(f'체인 검증 실패 {len(problems)}건: {problems[:3]}')
    params = trad['summary'].get('parameters') or {}
    traditional_info = {'methods': TRAD_METHODS, 'parameters': params, 'environment': trad['summary'].get('environment'),
                        'script_sha256': trad['summary'].get('script_sha256'), 'source_frames_sha256': trad['summary'].get('source_frames_sha256'),
                        'summary_path': str(trad['summary_path']), 'summary_sha256': trad['summary_sha'],
                        'frames_path': str(trad['frames_path']), 'frames_sha256': trad['frames_sha'], 'png_rule': trad['png_rule'],
                        'rows': len(trad['records']), 'verification': {k: v for k, v in trad['verification'].items() if k != 'content'},
                        'detector_recorded': trad['summary'].get('detector') or trad['summary'].get('yolo'),
                        'expected_detector': {'name': det.DETECTOR_NAME,
                                              'weights_sha256': (src['det_summary'].get('detector') or {}).get('weights_sha256'),
                                              'config': (src['det_summary'].get('identity_inputs') or {}).get('config')}}
    manifest = rewrite_paths(copy.deepcopy(src['manifest']), prefixes, new_root)
    manifest.update(suite_version=SUITE_VERSION, methods=ALL_DEFS,
                    limitations=list(manifest.get('limitations') or de.LIMITATIONS) + LIMITATIONS_NEW)
    manifest['provenance'] = {**(src['manifest'].get('provenance') or {}), 'derived_from': str(source_root),
                              'derived_from_manifest_sha256': src['manifest_sha'], 'traditional': traditional_info}
    for c in manifest['clips']:
        if not _inside(Path(c['reference_dir']).resolve(), out_root):
            raise TraditionalError(f'{c["id"]}: reference_dir가 새 root 밖입니다(원본 참조를 가리키면 안 됨): {c["reference_dir"]}')
    left = find_refs(manifest, prefixes)
    if left:
        raise TraditionalError(f'새 manifest에 원본 root 경로가 남아 있습니다: {left[:3]}')
    de.write_records(res / 'frames.jsonl', all_records)
    de.write_csv(res / 'frames.csv', all_records, de.FRAME_FIELDS)
    de.write_json(res / 'inputs_manifest.json', manifest)
    for cid in clip_ids:
        de.write_records(res / cid / 'frames.jsonl', [r for r in all_records if r['clip_id'] == cid])
    frames_sha, manifest_sha = de.sha256_file(res / 'frames.jsonl'), de.sha256_file(res / 'inputs_manifest.json')

    # 4) 요약·공통 프레임·그룹
    clip_summaries = copy.deepcopy(src['summary']['clips'])
    q_by = {}
    for r in all_records:
        q_by.setdefault((r['clip_id'], r['method']), []).append(r)
    for cid in clip_ids:
        for m in TRAD_METHODS:
            clip_summaries[cid]['methods'][m] = summarize_traditional(by_id[cid], m, q_by[(cid, m)], q_by[(cid, 'original')], params)
    common, common_flat = build_common_all(all_records)
    de.write_json(res / 'common_frame_summary.json', common)
    de.write_csv(res / 'common_frame_summary.csv', common_flat,
                 ['clip_id', 'method', 'metric', 'mean', 'std', 'common_n', 'delta_original', 'available_n', 'total', 'best'])
    group = group_all(clip_summaries)
    de.write_json(res / 'group_summary.json', group)
    de.write_csv(res / 'group_summary.csv', [{'condition': ck, 'method': m, 'metric': k, **e}
                                             for ck, g in group['groups'].items() for m, me in g['methods'].items()
                                             for k, e in me['metrics'].items()], de.GROUP_FIELDS)

    # 5) 영상(표시용, 새 파일만)
    expected = {}
    for r in all_records:
        if r['method'] in ('original', *TRAD_METHODS):
            expected[(r['clip_id'], r['method'], r['frame_id'])] = r['output_sha256']
    q_videos = {}
    for c in manifest['clips']:
        exp = {(m, i): sha for (cid, m, i), sha in expected.items() if cid == c['id']}
        exp.update({(de.REFERENCE, i): sha for i, sha in enumerate(c.get('reference_array_sha256') or [])})
        if len(c.get('reference_array_sha256') or []) != c['frame_count']:
            raise TraditionalError(f'{c["id"]}: reference_array_sha256이 프레임 수와 다릅니다')
        q_videos[c['id']] = quality_videos(c, res, writer_factory, exp, log)

    det_dir = res / det.OUT_DIR
    new_det = [detection_record(t, by_id[t['_clip']], index[(t['_clip'], 'original', t['frame_id'])]) for t in trad['records']]
    for r in new_det:
        if (r['clip_id'], r['method'], r['frame_id']) in src['det_keys']:
            raise TraditionalError(f'탐지 기록 중복: {r["clip_id"]}/{r["method"]}/{r["frame_id"]}')
    det_records = src['det_records'] + new_det
    recs_by_key = {}
    for r in det_records:
        recs_by_key.setdefault((r['clip_id'], r['method']), []).append(r)
    for v in recs_by_key.values():
        v.sort(key=lambda r: r['frame_id'])
    plan = det.load_plan(out_root)
    det_videos = []
    for info in plan['clips']:
        det_videos += detection_videos(info, plan, recs_by_key, det_dir, writer_factory, log)
    n_clips = len(clip_ids)
    n_quality_mp4 = sum(1 for v in q_videos.values() for k in v if k.endswith('.mp4'))
    if n_quality_mp4 != 4 * n_clips or len(det_videos) != 4 * n_clips:
        raise TraditionalError(f'새 영상 수 불일치: 화질 {n_quality_mp4}, 탐지 {len(det_videos)} (기대 각 {4 * n_clips})')

    # 6) 탐지 기록·요약(해시는 새 frames.jsonl/inputs_manifest.json 기준)
    det.write_records(det_dir, det_records)
    ds = rewrite_paths(copy.deepcopy(src['det_summary']), prefixes, new_root)
    for cid in clip_ids:
        c = ds['clips'][cid]
        old = c['methods']
        new_methods = {m: v for m, v in old.items() if m != det.REFERENCE}
        for m in TRAD_METHODS:
            new_methods[m] = {**detection_stats(recs_by_key[(cid, m)]), 'is_reference': False, 'display_video': f'{cid}/{m}/display.mp4',
                              'detection_source': DETECTION_SOURCE}
        if det.REFERENCE in old:
            new_methods[det.REFERENCE] = old[det.REFERENCE]
        c['methods'] = new_methods
        c['comparisons'] = {**(c.get('comparisons') or {}), **{n: ms + [det.REFERENCE] for n, ms in COMPARISONS_NEW.items()}}
    ii = ds.setdefault('identity_inputs', {})
    ii['comparisons'] = {cid: ds['clips'][cid]['comparisons'] for cid in clip_ids}
    identity_inputs = {'kind': 'merged', 'source_detection_identity': src['det_summary'].get('identity'),
                       'source_detection_summary_sha256': src['det_summary_sha'], 'source_detection_frames_sha256': src['det_frames_sha'],
                       'traditional_frames_sha256': trad['frames_sha'], 'traditional_summary_sha256': trad['summary_sha'],
                       'traditional_png_sha256': hashlib.sha256(''.join(f'{r["_clip"]}/{r["method"]}/{r["frame_id"]}:{r["_png_sha256"]}\n'
                                                                        for r in trad['records']).encode()).hexdigest(),
                       'encoder': det.ENCODER, 'layout_version': det.LAYOUT_VERSION, 'labels': DET_LABELS}
    ds.update(generated_at=de.now_iso(), source_frames_sha256=frames_sha, source_manifest_sha256=manifest_sha,
              identity=det.canonical_sha256(identity_inputs), total_frames=len(det_records),
              videos=list(src['det_summary'].get('videos') or []) + det_videos, errors=[])
    ds['notes'] = {**(ds.get('notes') or {}), 'traditional': '전통 기법(gamma_05·clahe_lab) 박스는 전통 실행 기록을 재사용했으며 이 실행에서 YOLO를 다시 돌리지 '
                                                              '않았습니다. detect_ms는 미측정이라 null(N/A)이고 detect_ms_valid=0입니다.'}
    ds['provenance'] = {'kind': 'merged', 'identity_inputs': identity_inputs,
                        'source_identity_inputs_note': 'identity_inputs는 원본 탐지 실행의 값이며 전통 행은 그 실행에서 만들어지지 않았습니다.',
                        'traditional_verification': traditional_info['verification'],
                        'expected_detector': traditional_info['expected_detector'],
                        'traditional_detector_recorded': traditional_info['detector_recorded']}
    det.write_summary_csv(det_dir, ds)
    with open(det_dir / 'summary.json', 'x', encoding='utf-8') as f:
        f.write(json.dumps(ds, ensure_ascii=False, indent=1, allow_nan=False) + '\n')

    # 7) 클립 메타(원본은 snapshot, 새 메타는 derived 표시 · 재사용 identity 없음)
    run_meta = rewrite_paths(copy.deepcopy(src['run_meta']), prefixes, new_root)
    for cid in clip_ids:
        src_meta_path = src['res'] / cid / 'clip_meta.json'
        src_meta = read_json(src_meta_path, f'{cid} clip_meta.json')
        added = {}
        for t in trad['records']:
            if t['_clip'] == cid:
                rel = f'{t["method"]}/{de.frame_name(t["frame_id"])}'
                added[rel] = t['_png_sha256']
        for key in q_videos[cid]:
            rel = key.split('/', 1)[1]
            added[rel] = de.sha256_file(res / cid / rel)
        added['frames.jsonl'] = de.sha256_file(res / cid / 'frames.jsonl')
        status = {**(src_meta.get('method_status') or {}), **{m: {'status': 'ok', 'source': 'traditional_reused'} for m in TRAD_METHODS}}
        videos = {**rewrite_paths(src_meta.get('videos') or {}, prefixes, new_root), **q_videos[cid]}
        meta = {'clip_id': cid, 'status': 'derived', 'derived_complete': True, 'kind': DERIVED_KIND,
                'reusable_by_pipeline': False,
                'note': '원본 체크포인트에서 파생된 클립입니다. degradation_experiment 재사용 identity가 아니며(identity_sha256=null) '
                        '원본 clip_meta는 source_snapshot/results/<clip>/clip_meta.json에 보존했습니다.',
                'identity_sha256': None,
                'identity': {'kind': 'merged', 'source_identity_sha256': src_meta.get('identity_sha256'),
                             'source_clip_meta_sha256': de.sha256_file(src_meta_path), 'traditional_frames_sha256': trad['frames_sha'],
                             'traditional_summary_sha256': trad['summary_sha'], 'traditional_script_sha256': traditional_info['script_sha256']},
                'method_status': status, 'model_info': src_meta.get('model_info'), 'chain_problems': [],
                'chain_digests': de.chain_digests([r for r in all_records if r['clip_id'] == cid]),
                'videos': videos, 'video_errors': [], 'source_file_sha256': src_meta.get('file_sha256'),
                'added_outputs_sha256': added, 'completed_at': de.now_iso()}
        write_new_json(res / cid / 'clip_meta.json', meta)
        rc = (run_meta.get('clips') or {}).get(cid)
        if isinstance(rc, dict):
            rc['method_status'] = status
            rc['videos'] = videos
            rc['chain_digests'] = meta['chain_digests']

    # 8) 메타데이터·요약 CSV·보고서·derivation
    gen = de.now_iso()
    derived = {'kind': DERIVED_KIND, 'source_suite_version': SOURCE_SUITE, 'source_experiment': str(source_root),
               'source_summary_sha256': src['summary_sha'], 'source_frames_sha256': src['frames_sha'],
               'source_manifest_sha256': src['manifest_sha'], 'traditional': traditional_info,
               'model_inference_rerun': False, 'yolo_inference_rerun': False, 'iqa_rerun': False,
               'note': '학습 모델 10방식 결과는 원본 root 그대로이며, 전통 기법 2방식은 별도 실행 기록을 검증 후 합쳤습니다.'}
    limitations = list(src['summary'].get('limitations') or de.LIMITATIONS) + LIMITATIONS_NEW
    summary = copy.deepcopy(src['summary'])
    summary.update(generated_at=gen, suite_version=SUITE_VERSION, run_status='complete', scope='full', full_suite=True,
                   detection_status='complete', limitations=limitations, clips=clip_summaries, derived=derived)
    summary['methods'] = {**summary.get('methods', {}),
                          **{m: {'parent': 'original', 'model': None, 'kind': 'traditional', 'label': d['label'], 'label_en': d['label_en'],
                                 'chain': [m], 'parameters': params.get(m)} for m, d in TRAD_DEFS.items()}}
    summary['definition'] = {**(summary.get('definition') or {}),
                             'traditional': '전통 기법(gamma_05·clahe_lab)은 열화 입력에 한 번 적용한 단독 결과(parent=original, 1차/2차 아님). '
                                            'enhance_ms = step_ms = cumulative_ms = 전통 실행의 algorithm_ms(별도 실행 측정).',
                             'derived': f'{DERIVED_KIND}: 모델·IQA·YOLO를 다시 실행하지 않고 원본 결과와 전통 기록을 합친 root'}
    de.write_csv(res / 'summary.csv', de.summary_rows(summary), de.SUMMARY_FIELDS)
    build_report(res / 'report.html', summary, group, {**traditional_info})
    run_meta.update(suite_version=SUITE_VERSION, methods=ALL_DEFS, limitations=limitations,
                    detection={'status': 'complete', 'reused': False, 'total_frames': len(det_records), 'identity': ds['identity'],
                               'source_detection_identity': src['det_summary'].get('identity'), 'kind': 'merged'},
                    chain_verification={'ok': True, 'problems': []}, manifest_sha256=manifest_sha, frames_jsonl_sha256=frames_sha,
                    common_frame_definition=common['definition'], derived=derived,
                    derived_run={'run_status': 'complete', 'started_at': started, 'finished_at': de.now_iso(),
                                 'argv': list(argv) if argv is not None else sys.argv,
                                 'code_sha256': {rel: (de.sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in CODE_FILES}})
    de.write_json(res / 'run_metadata.json', run_meta)

    # 9) 최종 검증: 원본·전통 입력 불변, 탐지 해시 최신, 기록 수
    after = source_state(watched)
    changed = [p for p, v in before.items() if after.get(p) != v]
    if changed:
        raise TraditionalError(f'실행 중 원본/전통 입력이 바뀌었습니다: {changed[:3]}')
    if de.sha256_file(res / 'frames.jsonl') != ds['source_frames_sha256'] or de.sha256_file(res / 'inputs_manifest.json') != ds['source_manifest_sha256']:
        raise TraditionalError('탐지 요약 해시가 새 frames.jsonl/inputs_manifest.json과 다릅니다')
    if len(read_jsonl(res / 'frames.jsonl', '새 frames.jsonl')) != len(all_records) or \
            len(read_jsonl(det_dir / 'frames.jsonl', '새 detection/frames.jsonl')) != len(det_records):
        raise TraditionalError('새 기록 파일의 행 수가 기대와 다릅니다')
    derivation = {'kind': DERIVED_KIND, 'suite_version': SUITE_VERSION, 'generated_at': gen, 'output_root': new_root, 'derived': derived,
                  'counts': {'quality_records': len(all_records), 'quality_records_source': len(src['records']),
                             'quality_records_added': len(new_q), 'detection_records': len(det_records),
                             'detection_records_added': len(new_det), 'quality_videos_added': n_quality_mp4,
                             'detection_videos_added': len(det_videos), 'mosaics_added': n_clips},
                  'files': {k: (v if isinstance(v, int) else sorted(v)) for k, v in stats.items()},
                  'snapshot': f'{SNAPSHOT}/ (원본 root 파일·다시 만든 집계/메타 원본 사본, 서버 제공 경로 아님)',
                  'active_root_excluded': stats['root_files_snapshot'],
                  'verification': '이 빌더는 새 결과의 verification.json을 쓰지 않습니다(독립 검증 후 별도 작성).',
                  'environment_comparability': {
                      'source_packages': ((src['run_meta'].get('run') or {}).get('environment') or {}).get('packages'),
                      'traditional_environment': trad['summary'].get('environment')},
                  'source_state_verified': True}
    de.write_json(res / DERIVATION, derivation)
    de.write_json(res / 'summary.json', summary)   # 완료 표시는 마지막
    marker = json.loads((out_root / MARKER).read_text(encoding='utf-8'))
    de.write_json(out_root / MARKER, {**marker, 'status': 'complete', 'completed_at': de.now_iso()})
    log(f'완료: {res / "report.html"} (화질 {len(all_records)}행 · 탐지 {len(det_records)}행 · 새 영상 {n_quality_mp4}+{len(det_videos)})')
    return summary


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='전통 기법(감마·CLAHE) 결과를 기존 합성 화질 열화 실험에 합친 새 root 생성(추론 없음)')
    ap.add_argument('--source', required=True, help='기존 실험 root(읽기 전용)')
    ap.add_argument('--traditional', required=True, help='전통 결과 폴더(요약 JSON·프레임 JSONL·PNG, 읽기 전용)')
    ap.add_argument('--output', required=True, help='새 root(존재하면 거부)')
    ap.add_argument('--traditional-frames', default=None, help=f'전통 프레임 JSONL(기본: {", ".join(FRAMES_CANDIDATES)} 중 하나)')
    ap.add_argument('--traditional-summary', default=None, help=f'전통 요약 JSON(기본: {", ".join(SUMMARY_CANDIDATES)} 중 하나)')
    ap.add_argument('--png-template', default=None, help='전통 PNG 상대 경로 템플릿(예: {clip}/{method}/f{frame:06d}.png)')
    return ap.parse_args(argv)


def main(argv=None, *, writer_factory=None, log=print):
    args = parse_args(argv)
    try:
        build(args.source, args.traditional, args.output, writer_factory=writer_factory, frames_file=args.traditional_frames,
              summary_file=args.traditional_summary, png_template=args.png_template,
              argv=['build_traditional_demo.py'] + list(argv) if argv is not None else None, log=log)
    except (TraditionalError, det.DetectionError) as e:
        log(f'실패: {e}')
        return 1
    return 0
