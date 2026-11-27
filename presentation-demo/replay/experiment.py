"""저장된 최종 실험(RUAS·1/2차 재추론) 결과를 읽기 전용으로 제공한다.

설정: manifest 옆 experiment.json(선택) = {"root": "<절대 실험 폴더>"}. 없으면 기능만 꺼지고 기존 시연은 그대로 동작한다.
경로는 요청에서 받지 않으며, 파일은 results/ 아래 고정 확장자와 root의 고정 지지 파일만 허용한다.
이 모듈은 추론 파이프라인(models/metrics/pipeline/manifest)을 import하지 않는다(캐시 fingerprint와 무관).
탐지 결과(results/detection/)는 선택 사항이며 없거나 오래되면 'detection'만 사용 불가로 표시한다(나머지 응답은 그대로).
프레임 추이 그래프용 clip 단위 값(frame_series)도 같은 허용 경로의 frames.jsonl만 읽는다(파일은 바꾸지 않음).
합성 화질 열화 suite(summary.suite_version 있음)는 run_status=complete·full_suite=true일 때만 사용 가능으로 응답한다.
"""
import hashlib
import json
import math
import re
import threading
from pathlib import Path
from urllib.parse import unquote

CONFIG_NAME = 'experiment.json'
SEGMENT_RE = re.compile(r'[A-Za-z0-9_][A-Za-z0-9._-]*')
CHUNK = 256 * 1024
# results/ 아래 허용 확장자(소문자만). HTML은 보고서 하나만 별도로 허용한다.
RESULT_TYPES = {'.json': 'application/json; charset=utf-8', '.jsonl': 'application/x-ndjson; charset=utf-8',
                '.csv': 'text/csv; charset=utf-8', '.png': 'image/png', '.mp4': 'video/mp4'}
REPORT = ('results', 'report.html')
ROOT_FILES = {'README.md', 'verification.json', 'ruas_verification.json', 'input_verification.json', 'provenance.json',
              'FINAL_STATUS.json', 'browser_verification.json', 'TEAM_INPUT.md'}
ROOT_TYPES = {'.md': 'text/plain; charset=utf-8', '.json': 'application/json; charset=utf-8'}
# 보고서는 정적 문서로만 보여 준다(스크립트 실행·외부 요청 차단).
REPORT_CSP = ("default-src 'none'; script-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; media-src 'self'; "
              "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
CLIP_KEYS = ('id', 'title', 'reference_type', 'fps', 'width', 'height', 'frame_count', 'start_sec', 'end_sec', 'source', 'license',
             'source_clip_id', 'condition', 'degradation')
MODEL_KEYS = ('status', 'error', 'device', 'precision', 'torch_threads', 'weights_label', 'checkpoint_variant', 'native_scale')
PACKAGE_KEYS = ('torch', 'torchvision', 'pyiqa', 'numpy')
DETECTION_SUMMARY = 'results/detection/summary.json'
DETECTION_FRAMES = 'results/detection/frames.jsonl'
NO_DETECTION = '탐지 결과 없음'
# frame_series가 보내는 프레임별 값(박스 좌표·경로·해시는 보내지 않는다)
QUALITY_FRAME_KEYS = ('niqe', 'brisque', 'psnr', 'ssim', 'lpips', 'mean_luma', 'saturation_fraction', 'dark_fraction',
                      'enhance_ms', 'cumulative_ms', 'psnr_exact_match')
DETECTION_FRAME_KEYS = ('detection_count', 'mean_confidence', 'detect_ms')
MAX_FRAMES = 100000
_JSONL_CACHE, _JSONL_LOCK = {}, threading.Lock()


class ExperimentError(Exception):
    """server.do_GET에서 HttpError처럼 JSON 오류로 바꾼다. headers는 416의 Content-Range 등."""

    def __init__(self, code, message, headers=None):
        super().__init__(message)
        self.code, self.message, self.headers = code, message, headers or {}


def load_root(manifest_path):
    """(resolve된 실험 root, None) 또는 (None, 사용 불가 사유)."""
    cfg = Path(manifest_path).parent / CONFIG_NAME
    if not cfg.is_file():
        return None, '최종 실험 설정(experiment.json)이 없습니다'
    try:
        root = json.loads(cfg.read_text(encoding='utf-8-sig')).get('root')
    except (ValueError, OSError, AttributeError) as e:
        return None, f'experiment.json을 읽을 수 없습니다: {type(e).__name__}'
    if not isinstance(root, str) or not root or not Path(root).is_absolute():
        return None, 'experiment.json의 root는 절대 경로 문자열이어야 합니다'
    root = Path(root).resolve()
    if not root.is_dir():
        return None, '실험 폴더가 없습니다(이동/삭제됨)'
    return root, None


def _read_json(path):
    # NaN/Infinity는 null(N/A)로 읽는다(응답은 allow_nan=False). 0으로 채우지 않는다.
    data = json.loads(path.read_text(encoding='utf-8'), parse_constant=lambda c: None)
    if not isinstance(data, dict):
        raise ValueError('JSON 객체가 아닙니다')
    return data


def _result_json(root, filename):
    path, _, _ = resolve_file(root, f'results/{filename}')
    return _read_json(path)


def _metadata(meta):
    run = meta.get('run') or {}
    env, models = run.get('environment') or {}, run.get('models') or {}
    return {'passes': meta.get('passes', run.get('passes')), 'started_at': run.get('started_at'), 'finished_at': run.get('finished_at'),
            'selected_clips': run.get('selected_clips'), 'settings': run.get('settings'),
            'environment': {'device': env.get('device'), 'platform': env.get('platform'), 'cpu_count': env.get('cpu_count'),
                            'packages': {k: (env.get('packages') or {}).get(k) for k in PACKAGE_KEYS}},
            'models': {name: {k: m.get(k) for k in MODEL_KEYS if k in m} for name, m in models.items() if isinstance(m, dict)},
            'failures': len(run.get('failures') or [])}


def _suite_incomplete(summary):
    """열화 체인 suite(suite_version 있음)는 run_status=complete이고 full_suite=true일 때만 사용 가능. 없으면 기존 실험(호환)."""
    if not isinstance(summary, dict) or 'suite_version' not in summary:
        return None
    if summary.get('run_status') != 'complete':
        return f'실험 실행이 완료되지 않았습니다(run_status={summary.get("run_status")!r})'
    if summary.get('full_suite') is not True:
        return f'부분 실행 결과(scope={summary.get("scope")!r}, 탐지 {summary.get("detection_status")!r})라 완료된 실험으로 표시하지 않습니다'
    return None


def _suite_block(root):
    """frame_series용: summary.json이 있으면 그 상태, 없으면 run_metadata의 suite 실행 상태로 미완료 suite를 막는다."""
    res = root / 'results'
    for name in ('summary.json', 'run_metadata.json'):
        if not (res / name).is_file():
            continue
        try:
            data = _result_json(root, name)
        except (ExperimentError, ValueError, OSError):
            return f'results/{name}을 읽을 수 없습니다'
        if name == 'summary.json':
            return _suite_incomplete(data)
        run = data.get('run') if isinstance(data.get('run'), dict) else {}
        if 'suite_version' in run:
            return f'실험 실행이 완료되지 않았습니다(run_status={run.get("run_status")!r})'
    return None


def api_payload(manifest_path):
    """GET /api/experiment. 요청마다 결과 JSON을 다시 읽어 팀원 결과 추가를 반영한다."""
    root, reason = load_root(manifest_path)
    if root is None:
        return {'available': False, 'reason': reason}
    res = root / 'results'
    try:
        summary = _result_json(root, 'summary.json')
        blocked = _suite_incomplete(summary)
        if blocked:
            return {'available': False, 'reason': blocked}
        manifest = _result_json(root, 'inputs_manifest.json')
    except ExperimentError:
        return {'available': False, 'reason': '결과 파일이 없거나 허용된 결과 폴더 밖을 가리킵니다'}
    except FileNotFoundError as e:
        return {'available': False, 'reason': f'결과 파일이 없습니다: results/{Path(e.filename or "").name}'}
    except (ValueError, OSError) as e:
        return {'available': False, 'reason': f'결과 JSON을 읽을 수 없습니다: {type(e).__name__}'}
    out = {'available': True, 'summary': summary,
           'manifest': {'clips': [{k: c.get(k) for k in CLIP_KEYS} for c in manifest.get('clips') or [] if isinstance(c, dict)]},
           'common': None, 'metadata': None, 'verification': None, 'warnings': []}
    for key, path, conv in (('common', res / 'common_frame_summary.json', None), ('metadata', res / 'run_metadata.json', _metadata),
                            ('verification', root / 'verification.json',
                             lambda v: {k: x for k, x in v.items() if isinstance(x, (bool, int, float, str)) or x is None})):
        if not path.is_file():
            continue
        try:
            safe_path, _, _ = resolve_file(root, path.relative_to(root).as_posix())
            data = _read_json(safe_path)
            out[key] = conv(data) if conv else data
        except (ValueError, OSError, AttributeError, ExperimentError) as e:
            out['warnings'].append(f'{path.name}: {type(e).__name__}')
    out['root_files'] = _root_files(root)
    out['detection'] = detection_payload(root)
    return out


def _root_files(root):
    """root 고정 지지 파일 중 resolve_file로 열 수 있는 실제 파일명만(정렬). 내용·경로는 보내지 않고 root 밖 symlink는 제외한다."""
    out = []
    for name in sorted(ROOT_FILES):
        try:
            resolve_file(root, name)
        except (ExperimentError, OSError, RuntimeError):
            continue
        out.append(name)
    return out


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def detection_payload(root):
    """results/detection/summary.json → {'available': True, ...요약} 또는 {'available': False, 'reason'}.

    완료 상태이고 기록된 원시 기록(frames.jsonl)·입력 manifest 해시가 현재 파일과 같을 때만 사용 가능이다.
    PNG 2040개를 매 요청 다시 해시하지 않는다(PNG 검증은 탐지 CLI가 실행 시 수행).
    """
    if not (root / 'results' / 'detection' / 'summary.json').is_file():
        return {'available': False, 'reason': NO_DETECTION}
    try:
        det = _read_json(resolve_file(root, DETECTION_SUMMARY)[0])
        frames_sha = _sha256(resolve_file(root, 'results/frames.jsonl')[0])
        manifest_sha = _sha256(resolve_file(root, 'results/inputs_manifest.json')[0])
    except ExperimentError:
        return {'available': False, 'reason': '탐지 요약 또는 원시 기록(frames.jsonl/inputs_manifest.json)이 없거나 허용된 결과 폴더 밖입니다'}
    except (ValueError, OSError) as e:
        return {'available': False, 'reason': f'탐지 요약을 읽을 수 없습니다: {type(e).__name__}'}
    if det.get('status') != 'complete':
        return {'available': False, 'reason': '탐지 결과가 완료 상태가 아닙니다'}
    if det.get('source_frames_sha256') != frames_sha:
        return {'available': False, 'reason': '탐지 이후 원시 프레임 기록(results/frames.jsonl)이 바뀌어 탐지 결과가 오래되었습니다. 탐지 CLI를 다시 실행하세요'}
    if det.get('source_manifest_sha256') != manifest_sha:
        return {'available': False, 'reason': '탐지 이후 입력 manifest(results/inputs_manifest.json)가 바뀌어 탐지 결과가 오래되었습니다. 탐지 CLI를 다시 실행하세요'}
    return {**det, 'available': True}


def _num(v):
    """유한한 숫자만 그대로 둔다. None/NaN/Infinity(1e999 포함)/문자열/bool은 None(N/A)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return v if math.isfinite(v) else None


def _jsonl_rows(path, keys):
    """frames.jsonl → ({clip_id: [축약 행]}, 읽지 못한 행 수). 경로·크기·수정 시각이 같으면 이전 파싱 결과를 재사용한다.

    반환 목록은 캐시와 공유하므로 호출자는 바꾸지 않는다.
    """
    st = path.stat()
    sig = (st.st_mtime_ns, st.st_size, keys)
    with _JSONL_LOCK:
        hit = _JSONL_CACHE.get(str(path))
        if hit and hit[0] == sig:
            return hit[1]
    by_clip, bad = {}, 0
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line, parse_constant=lambda c: None)
            except ValueError:
                bad += 1
                continue
            if not isinstance(rec, dict) or not isinstance(rec.get('clip_id'), str) or not isinstance(rec.get('method'), str):
                bad += 1
                continue
            by_clip.setdefault(rec['clip_id'], []).append({k: rec.get(k) for k in ('method', 'frame_id', 'timestamp', 'errors', *keys)})
    out = (by_clip, bad)
    with _JSONL_LOCK:
        if len(_JSONL_CACHE) >= 8:
            _JSONL_CACHE.clear()
        _JSONL_CACHE[str(path)] = (sig, out)
    return out


def _align(rows, n, timestamps, keys, label, warnings, reasons=None):
    """행을 frame_id 위치(0..n-1)에 놓는다. 없는 프레임은 None. 같은 (method, frame_id)가 다시 나오면 첫 행만 쓴다."""
    methods, series, seen = [], {}, set()
    skipped = dup = ts_bad = 0
    for r in rows:
        m, fid = r['method'], r.get('frame_id')
        if not SEGMENT_RE.fullmatch(m) or isinstance(fid, bool) or not isinstance(fid, int) or not 0 <= fid < n:
            skipped += 1
            continue
        if (m, fid) in seen:
            dup += 1
            continue
        seen.add((m, fid))
        if m not in series:
            methods.append(m)
            series[m] = {k: [None] * n for k in keys}
        for k in keys:
            v = r.get(k)
            series[m][k][fid] = (v if isinstance(v, bool) else None) if k == 'psnr_exact_match' else _num(v)
        t = _num(r.get('timestamp'))
        if t is not None and timestamps[fid] is not None and abs(t - timestamps[fid]) > 1e-6:
            ts_bad += 1
        errs = r.get('errors')
        if reasons is not None and isinstance(errs, dict):
            for k, msg in errs.items():
                if k in keys and isinstance(msg, str) and msg:
                    lst = reasons.setdefault(m, {}).setdefault(k, [])
                    if msg[:200] not in lst and len(lst) < 3:
                        lst.append(msg[:200])
    if skipped:
        warnings.append(f'{label}: frame_id가 없거나 구간 밖인 기록 {skipped}행 제외')
    if dup:
        warnings.append(f'{label}: 같은 방식·frame_id 중복 기록 {dup}행 제외(첫 행 사용)')
    if ts_bad:
        warnings.append(f'{label}: timestamp가 입력 manifest와 다른 기록 {ts_bad}행(frame_id 기준으로 정렬)')
    return methods, series


def _detection_series(root, clip_id, n, timestamps, warnings):
    """탐지가 사용 가능(완료·원시 기록 해시 일치)일 때만 프레임별 탐지 수/confidence/탐지 시간을 준다. 오래된 탐지 자료는 보내지 않는다."""
    det = detection_payload(root)
    if det.get('available') is not True:
        return {'available': False, 'reason': det.get('reason') or NO_DETECTION}
    try:
        by_clip, bad = _jsonl_rows(resolve_file(root, DETECTION_FRAMES)[0], DETECTION_FRAME_KEYS)
    except ExperimentError:
        return {'available': False, 'reason': '탐지 프레임 기록(results/detection/frames.jsonl)이 없거나 허용된 결과 폴더 밖입니다'}
    except (ValueError, OSError) as e:
        return {'available': False, 'reason': f'탐지 프레임 기록을 읽을 수 없습니다: {type(e).__name__}'}
    if bad:
        warnings.append(f'results/detection/frames.jsonl: 읽을 수 없는 행 {bad}개 제외')
    methods, series = _align(by_clip.get(clip_id, []), n, timestamps, DETECTION_FRAME_KEYS, 'results/detection/frames.jsonl', warnings)
    missing = {m: sum(v is None for v in s['detection_count']) for m, s in series.items()}
    return {'available': True, 'methods': methods, 'series': series, 'missing_frames': {m: k for m, k in missing.items() if k},
            'generated_at': det.get('generated_at')}


def frame_series(manifest_path, clip_id):
    """GET /api/experiment/frames?clip_id=. 선택 클립의 프레임별 화질·밝기·시간·탐지 값(그래프용, 읽기 전용).

    값은 frame_id(0..frame_count-1) 위치에 정렬하고 없는 값은 null(0으로 채우지 않음). 탐지 0개는 0 그대로 둔다.
    """
    if not isinstance(clip_id, str) or not SEGMENT_RE.fullmatch(clip_id):
        raise ExperimentError(400, 'clip_id 형식이 올바르지 않습니다')
    root, reason = load_root(manifest_path)
    if root is None:
        return {'available': False, 'reason': reason}
    blocked = _suite_block(root)
    if blocked:
        return {'available': False, 'reason': blocked}
    try:
        manifest = _result_json(root, 'inputs_manifest.json')
        by_clip, bad = _jsonl_rows(resolve_file(root, 'results/frames.jsonl')[0], QUALITY_FRAME_KEYS)
    except ExperimentError:
        return {'available': False, 'reason': '원시 프레임 기록(results/frames.jsonl) 또는 입력 manifest가 없거나 허용된 결과 폴더 밖입니다'}
    except (ValueError, OSError) as e:
        return {'available': False, 'reason': f'원시 프레임 기록을 읽을 수 없습니다: {type(e).__name__}'}
    clips = manifest.get('clips') if isinstance(manifest.get('clips'), list) else []
    clip = next((c for c in clips if isinstance(c, dict) and c.get('id') == clip_id), None)
    if clip is None:
        raise ExperimentError(404, f'실험 manifest에 없는 clip_id: {clip_id}')
    n = clip.get('frame_count')
    if isinstance(n, bool) or not isinstance(n, int) or not 0 < n <= MAX_FRAMES:
        return {'available': False, 'reason': f'{clip_id}: frame_count가 올바르지 않습니다'}
    fps = _num(clip.get('fps'))
    fps = fps if fps and fps > 0 else None
    ts = clip.get('timestamps')
    timestamps = [_num(t) for t in ts] if isinstance(ts, list) and len(ts) == n else [None] * n
    if fps:
        timestamps = [t if t is not None else i / fps for i, t in enumerate(timestamps)]
    warnings = [f'results/frames.jsonl: 읽을 수 없는 행 {bad}개 제외'] if bad else []
    reasons = {}
    methods, series = _align(by_clip.get(clip_id, []), n, timestamps, QUALITY_FRAME_KEYS, 'results/frames.jsonl', warnings, reasons)
    return {'available': True, 'clip_id': clip_id, 'reference_type': clip.get('reference_type'), 'fps': fps, 'frame_count': n,
            'frame_ids': list(range(n)), 'timestamps': timestamps,
            'quality': {'methods': methods, 'series': series, 'reasons': reasons},
            'detection': _detection_series(root, clip_id, n, timestamps, warnings), 'warnings': warnings}


def resolve_file(root, rel):
    """/experiment/<rel> → (실제 파일, Content-Type, 추가 헤더). 허용 목록 밖이면 ExperimentError."""
    parts = unquote(rel).split('/')
    if not all(SEGMENT_RE.fullmatch(p) and p not in ('.', '..') and '.bak-' not in p for p in parts):
        raise ExperimentError(404, '허용되지 않은 실험 경로')
    name, extra = parts[-1], {}
    if len(parts) == 1 and name in ROOT_FILES:
        ctype = ROOT_TYPES[Path(name).suffix]
    elif tuple(parts) == REPORT:
        ctype, extra = 'text/html; charset=utf-8', {'Content-Security-Policy': REPORT_CSP}
    elif len(parts) >= 2 and parts[0] == 'results' and Path(name).suffix in RESULT_TYPES:
        ctype = RESULT_TYPES[Path(name).suffix]
    else:
        raise ExperimentError(403, '제공하지 않는 실험 파일 형식/경로')
    path = root.joinpath(*parts).resolve()   # 심볼릭 링크를 풀어 root 밖이면 거부
    if root not in path.parents or not path.is_file():
        raise ExperimentError(404, '없는 실험 파일')
    if parts[0] == 'results':
        results = (root / 'results').resolve()
        if root not in results.parents or results not in path.parents:
            raise ExperimentError(404, '허용된 결과 폴더 밖의 파일')
    return path, ctype, extra


def parse_range(header, size):
    """단일 bytes Range → (start, end) 포함 구간. None이면 전체(200).

    잘못된 형식·다중 범위·end<start는 무시(200), 만족 불가(start>=size, 0 suffix)는 416.
    """
    if not header:
        return None
    m = re.fullmatch(r'\s*bytes=(\d*)-(\d*)\s*', header)
    if not m or m.group(1) == m.group(2) == '':
        return None
    first, last = m.groups()
    if first == '':
        n = int(last)
        if n == 0 or size == 0:
            raise ExperimentError(416, '요청 범위를 만족할 수 없습니다', {'Content-Range': f'bytes */{size}'})
        return max(0, size - n), size - 1
    start = int(first)
    end = size - 1 if last == '' else int(last)
    if last != '' and end < start:
        return None
    if start >= size:
        raise ExperimentError(416, '요청 범위를 만족할 수 없습니다', {'Content-Range': f'bytes */{size}'})
    return start, min(end, size - 1)


def copy_range(src, dst, start, length):
    """열린 파일 src의 start부터 length 바이트를 CHUNK 단위로 dst에 쓴다(전체를 메모리에 올리지 않음)."""
    src.seek(start)
    while length > 0:
        buf = src.read(min(CHUNK, length))
        if not buf:
            break
        dst.write(buf)
        length -= len(buf)
