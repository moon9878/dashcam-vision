"""영상 디코드 → 원본/3모델 독립 처리 → 탐지 → 평가 → 캐시 기록, 그리고 캐시 상태(stale) 판정.

캐시 레이아웃: <output>/<dataset_id>/<video_id>/result.json + <variant>/f<frame_id:06d>.jpg
frame_id는 0부터 순차 디코드한 인덱스이며 timestamp*fps로 역산하지 않는다.
"""
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import time
import traceback
from pathlib import Path

from . import metrics
from .manifest import check_entry_files, check_id, load_manifest, probe_video, sha256_file
from .models import (ENHANCERS, assets_fingerprint, configure_models, default_model_settings, load_assets_config, load_models,
                     normalize_tuning, package_versions, sci_weight_options)

PIPELINE_VERSION = 2
APP_SOURCES = ['manifest.py', 'models.py', 'metrics.py', 'pipeline.py']  # 결과에 영향을 주는 코드만(server/UI 변경은 캐시를 무효화하지 않음)
SCHEMA_VERSION = 1
VARIANTS = ['original'] + ENHANCERS
DEFAULT_SETTINGS = {
    'max_width': 320, 'jpeg_quality': 90, 'default_start_sec': 0.0, 'default_duration_sec': 2.0,
    'conf': 0.25, 'iou': 0.7, 'imgsz': 640, 'device': 'cpu', 'warmup': 1, 'torch_threads': 4,
}
TIMING_SCOPE = {
    'clock': 'time.perf_counter', 'device': 'cpu',
    'warmup': '변형마다 첫 프레임으로 warmup 횟수만큼 먼저 추론하며 측정/결과에서 제외',
    'enhance_ms': '개선/복원 모델 호출(텐서 변환·forward·uint8 변환 포함). 원본은 0',
    'detect_ms': 'YOLO predict(ndarray 입력, 모델 내부 전/후처리 포함)',
    'total_ms': 'enhance_ms + detect_ms', 'fps': '1000 / total_ms 평균',
    'excluded': '영상 디코드, resize, JPEG 저장, 화질/탐지 지표 계산, 모델 로딩, 캐시 파일 I/O',
}
LIMITATIONS = [
    'Real-ESRGAN 출력은 4배 해상도라 NIQE/BRISQUE는 변형별 고유 해상도에서 계산되어 직접 비교에 한계가 있음',
    '참조 지표(PSNR/SSIM/LPIPS)는 reference_alignment 선언(verified)과 함께 참조 영상의 fps/해상도/프레임 존재를 확인한 뒤에만 계산하지만, '
    '내용이 실제로 같은 장면인지는 검증하지 않음; 변형 해상도가 참조와 다르면(Real-ESRGAN) 변형을 참조 크기로 INTER_AREA 축소해 비교',
    'PSNR이 참조와 완전 일치(MSE=0)이면 값은 null이고 psnr_exact_match=true(∞)로 기록하며 영상 평균은 유한한 프레임만 사용',
    '탐지 수/평균 신뢰도는 정확도가 아님. P/R/F1/mAP는 GT가 있을 때만 계산(AP는 conf>=0.25 탐지만 사용)',
    '화질/탐지 지표는 JPEG 저장 전 메모리 프레임 기준이며 UI에 보이는 JPEG와 미세하게 다를 수 있음',
]


def validate_settings(s):
    def num(name, lo, hi=None, integer=False):
        v = s[name]
        ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= lo and (hi is None or v <= hi)
        if integer:
            ok = ok and isinstance(v, int)
        if not ok:
            raise ValueError(f'설정 {name}이 범위를 벗어났습니다: {v!r}')
    num('max_width', 32, integer=True)
    num('jpeg_quality', 1, 100, integer=True)
    num('default_start_sec', 0)
    num('default_duration_sec', 0.01)
    num('conf', 0, 1)
    num('iou', 0, 1)
    num('imgsz', 32, integer=True)
    num('warmup', 0, integer=True)
    num('torch_threads', 1, integer=True)
    if s['device'] != 'cpu':
        raise ValueError(f'device는 cpu만 지원합니다: {s["device"]!r}')
    if 'model_settings' in s:  # 값 범위/가중치 라벨은 normalize_tuning이 검증한다. 여기서는 구조만 확인
        ms = s['model_settings']
        if not isinstance(ms, dict) or set(ms) != {'zerodce', 'sci', 'realesrgan'}:
            raise ValueError('model_settings는 zerodce/sci/realesrgan 구역을 모두 가진 객체여야 합니다')


def effective_segment(entry, settings):
    start = entry['start_sec'] if entry['start_sec'] is not None else settings['default_start_sec']
    end = entry['end_sec'] if entry['end_sec'] is not None else start + settings['default_duration_sec']
    return start, end


def video_dir(out_root, dataset_id, video_id):
    """<output>/<dataset>/<video>. 심볼릭 링크 등으로 실제 output root 밖을 가리키면 거부한다."""
    root = Path(out_root)
    d = root / check_id('dataset_id', dataset_id) / check_id('video_id', video_id)
    if root.resolve() not in d.resolve().parents:
        raise ValueError(f'캐시 경로가 output 폴더 밖을 가리킵니다(심볼릭 링크?): {d}')
    return d


VARIANTS_DIR = '.variants'
KEY_RE = re.compile(r'[0-9a-f]{16}')


def variant_dir(out_root, dataset_id, video_id, key):
    """설정 조합 결과 폴더 <output>/.variants/<dataset>/<video>/<key>. '.'으로 시작해 dataset ID 폴더와 겹치지 않는다."""
    if not isinstance(key, str) or not KEY_RE.fullmatch(key):
        raise ValueError(f'설정 키 형식이 올바르지 않습니다: {key!r}')
    root = Path(out_root)
    d = root / VARIANTS_DIR / check_id('dataset_id', dataset_id) / check_id('video_id', video_id) / key
    if root.resolve() not in d.resolve().parents:
        raise ValueError(f'캐시 경로가 output 폴더 밖을 가리킵니다(심볼릭 링크?): {d}')
    return d


def settings_key(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode('utf-8')).hexdigest()[:16]


def variant_settings(base, assets, raw):
    """기본 결과의 설정(base)에 사용자 설정을 얹은 (settings, key, normalized)를 돌려준다. 기본 설정과 같으면 key=None.

    normalized = {'model_settings': 전체 값, 'yolo': {conf, iou, imgsz}}. 입력은 normalize_tuning이 엄격히 검증한다.
    """
    ms, yolo = normalize_tuning(raw, assets)
    s = {k: v for k, v in base.items() if k != 'model_settings'}
    s.update(yolo)
    if ms != default_model_settings(assets):
        s['model_settings'] = ms
    validate_settings(s)
    key = None if s == base else settings_key(s)
    return s, key, {'model_settings': ms, 'yolo': yolo}


def tuning_of(settings, assets):
    """결과 설정에서 화면/내보내기용 모델 설정과 탐지 설정을 뽑는다(없으면 기본값)."""
    custom = settings.get('model_settings') or {}
    ms = {k: {**v, **(custom.get(k) or {})} for k, v in default_model_settings(assets).items()}
    return {'model_settings': ms, 'yolo': {k: settings[k] for k in ('conf', 'iou', 'imgsz')}}


def app_digest():
    h = hashlib.sha256()
    for name in APP_SOURCES:
        h.update(f'{name}:{sha256_file(Path(__file__).resolve().parent / name)}\n'.encode())
    return h.hexdigest()


# ---------- identity / stale ----------

def identity_components(entry, settings, assets):
    def ref(key):
        p = entry[key]
        return None if p is None else {'path': str(p), 'sha256': sha256_file(p)}
    comp = {
        'pipeline_version': PIPELINE_VERSION, 'app_digest': app_digest(), 'packages': package_versions(),
        'video': ref('video_path'), 'segment': list(effective_segment(entry, settings)),
        'reference': ref('reference_path'), 'annotation': ref('annotation_path'),
        'reference_alignment': entry['reference_alignment'],
        'settings': settings, 'assets': assets_fingerprint(assets),
    }
    label = (settings.get('model_settings') or {}).get('sci', {}).get('weights')
    if label:  # 선택한 SCI 가중치 파일의 내용도 결과를 결정한다
        path = sci_weight_options(assets).get(label)
        comp['sci_selected_weights'] = {'label': label, 'sha256': sha256_file(path) if path else None}
    return json.loads(json.dumps(comp))


def identity_diff(old, new):
    out = []
    for k in sorted(set(old) | set(new)):
        if old.get(k) == new.get(k):
            continue
        if isinstance(old.get(k), dict) and isinstance(new.get(k), dict):
            out += [f'{k}.{sub}' for sub in sorted(set(old[k]) | set(new[k])) if old[k].get(sub) != new[k].get(sub)]
        else:
            out.append(k)
    return out


def result_dir(out_root, dataset_id, video_id, key=None):
    return video_dir(out_root, dataset_id, video_id) if key is None else variant_dir(out_root, dataset_id, video_id, key)


def read_result(out_root, dataset_id, video_id, key=None):
    return json.loads((result_dir(out_root, dataset_id, video_id, key) / 'result.json').read_text(encoding='utf-8'))


def cache_state(entry, out_root, assets, settings=None, key=None):
    """{'state': not_processed|invalid_cache|stale|ok|partial|failed, 'reasons': [...], 'error': str|None}.

    settings를 주면 그 설정 기준으로, 없으면 캐시에 기록된 설정 기준으로 입력 identity를 다시 계산해 비교한다.
    """
    try:
        path = result_dir(out_root, entry['dataset_id'], entry['video_id'], key) / 'result.json'
    except ValueError as e:
        return {'state': 'invalid_cache', 'reasons': [], 'error': str(e)}
    if not path.is_file():
        return {'state': 'not_processed', 'reasons': [], 'error': None}
    try:
        result = json.loads(path.read_text(encoding='utf-8'))
        old = result['identity']['components']
        used = settings if settings is not None else result['settings']
        new = identity_components(entry, used, assets)
    except Exception as e:
        return {'state': 'invalid_cache', 'reasons': [], 'error': f'{type(e).__name__}: {e}'}
    reasons = identity_diff(old, new)
    if reasons:
        return {'state': 'stale', 'reasons': reasons, 'error': None}
    return {'state': result.get('status', 'failed'), 'reasons': [], 'error': result.get('error')}


# ---------- 디코드 ----------

def resize_width(frame, max_width):
    """폭이 max_width보다 크면 비율 유지 축소(INTER_AREA). 확대하지 않는다."""
    import cv2
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    return cv2.resize(frame, (max_width, max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def scan_timestamps(path, fps, end_sec):
    """0번 프레임부터 순차 grab하며 CAP_PROP_POS_MSEC 관측값(초)을 모은다. end_sec를 넘으면 멈춘다."""
    import cv2
    cap, obs = cv2.VideoCapture(str(path)), []
    try:
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            obs.append(t)
            if t >= end_sec and (len(obs) - 1) / fps >= end_sec:
                break
    finally:
        cap.release()
    return obs


def choose_timestamps(obs, fps):
    note = '백엔드가 POS_MSEC를 index/fps로 계산해 돌려주면 가변 FPS(VFR)는 감지할 수 없음'
    valid = bool(obs) and all(math.isfinite(t) and t >= 0 for t in obs) and all(b > a for a, b in zip(obs, obs[1:]))
    if valid:
        dev = max(abs(t - i / fps) for i, t in enumerate(obs))
        warning = None
        if dev > 0.5 / fps:
            warning = f'관측 timestamp가 index/fps와 최대 {dev * 1000:.1f}ms 어긋남: 가변 FPS(VFR) 또는 시작 오프셋 가능'
        return list(obs), {'source': 'CAP_PROP_POS_MSEC', 'max_deviation_ms': dev * 1000, 'warning': warning, 'note': note}
    ts = [i / fps for i in range(len(obs))]
    return ts, {'source': 'index/fps', 'max_deviation_ms': None, 'note': note,
                'warning': 'CAP_PROP_POS_MSEC가 유효/단조 증가하지 않아 index/fps로 대체함: VFR이면 시간 정확도를 보장할 수 없음'}


def decode_frames(path, wanted, transform):
    """0번부터 순차 디코드해 wanted 인덱스만 transform해 보관한다. (frames, 첫 프레임 (W,H))를 반환."""
    import cv2
    cap, out, size = cv2.VideoCapture(str(path)), {}, None
    try:
        for idx in range(max(wanted) + 1):
            ok, frame = cap.read()
            if not ok or frame is None:
                raise ValueError(f'{path}: 프레임 {idx} 디코드 실패(영상이 더 짧거나 스캔과 불일치)')
            if size is None:
                size = (frame.shape[1], frame.shape[0])
            if idx in wanted:
                out[idx] = transform(frame)
    finally:
        cap.release()
    return out, size


# ---------- 처리 ----------

def _clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _err(e):
    return f'{type(e).__name__}: {e}'


def _status(ok, reason=None):
    return {'status': 'ok' if ok else 'unavailable', 'reason': None if ok else reason}


def _prepare_reference(entry, selected, size, probe):
    """(frames{frame_id: 참조 프레임}, 사유|None, 기록용 info). 사유가 있으면 참조 지표 계산을 거부한다.

    verified 선언 외에 참조 영상을 실제로 열어 fps/해상도/프레임 수를 원본과 대조한다.
    fps나 해상도가 다르면 보정 매핑(시간 재샘플링/좌표 변환)을 지원하지 않으므로 거부한다.
    """
    info = {'path': None if entry['reference_path'] is None else str(entry['reference_path']),
            'alignment': entry['reference_alignment'], 'probe': None}
    if entry['reference_path'] is None:
        return {}, metrics.NO_REFERENCE, info
    al = entry['reference_alignment']
    if al is None:
        return {}, '참조 정렬 정보(reference_alignment) 없음: 계산 거부', info
    if not al['verified']:
        return {}, 'reference_alignment.verified가 true가 아님: 계산 거부', info
    try:
        import cv2
        rp = probe_video(entry['reference_path'])
        info['probe'] = rp
        if abs(rp['fps'] - probe['fps']) > 0.01:
            return {}, (f'참조 fps({rp["fps"]:.3f})가 원본 fps({probe["fps"]:.3f})와 달라 계산 거부: '
                        f'fps 보정 매핑은 지원하지 않음'), info
        if (rp['width'], rp['height']) != (probe['width'], probe['height']):
            return {}, (f'참조 해상도 {rp["width"]}x{rp["height"]}가 원본 {probe["width"]}x{probe["height"]}와 달라 계산 거부: '
                        f'좌표/해상도 보정 매핑은 지원하지 않음'), info
        wanted = {i + al['frame_offset'] for i in selected}
        if min(wanted) < 0:
            return {}, f'frame_offset={al["frame_offset"]} 적용 시 참조 프레임 번호가 음수(최소 {min(wanted)}): 계산 거부', info
        if rp['frame_count_reported'] > 0 and max(wanted) >= rp['frame_count_reported']:
            return {}, (f'참조에 프레임 {max(wanted)}가 없음(보고된 프레임 수 {rp["frame_count_reported"]}, '
                        f'offset {al["frame_offset"]}): 계산 거부'), info
        frames, _ = decode_frames(entry['reference_path'], wanted,
                                  lambda f: cv2.resize(f, size, interpolation=cv2.INTER_AREA) if (f.shape[1], f.shape[0]) != size else f)
        return {i: frames[i + al['frame_offset']] for i in selected}, None, info
    except Exception as e:
        return {}, f'참조 영상을 읽을 수 없음: {_err(e)}', info


def _prepare_gt(entry):
    if entry['annotation_path'] is None:
        return None, metrics.NO_GT
    try:
        return metrics.load_gt(entry['annotation_path']), None
    except Exception as e:
        return None, f'GT 파싱 실패: {_err(e)}'


def _run_variant(enhancer, detector, img):
    t0 = time.perf_counter()
    out = img if enhancer is None else enhancer(img)
    t1 = time.perf_counter()
    dets = detector(out)
    t2 = time.perf_counter()
    enhance_ms = 0.0 if enhancer is None else (t1 - t0) * 1000
    detect_ms = (t2 - t1) * 1000
    return out, dets, {'enhance_ms': enhance_ms, 'detect_ms': detect_ms, 'total_ms': enhance_ms + detect_ms}


def _quality(out, ref, iqa, lpips):
    """(quality, quality_errors). 지표 하나의 실패는 그 지표만 None+사유로 남기고 프레임 결과는 유지한다."""
    import cv2
    values, errors = iqa.score(out)
    q = {**values, 'psnr': None, 'ssim': None, 'lpips': None, 'psnr_exact_match': False}
    if ref is not None:
        cmp = out if out.shape == ref.shape else cv2.resize(out, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
        calls = {'psnr': lambda: metrics.psnr(cmp, ref), 'ssim': lambda: metrics.ssim(cmp, ref)}
        if lpips.available:
            calls['lpips'] = lambda: lpips(cmp, ref)
        for name, fn in calls.items():
            try:
                v = fn()
            except Exception as e:
                errors[name] = f'{name} 계산 실패: {_err(e)}'
                continue
            if name == 'psnr' and math.isinf(v):
                q['psnr_exact_match'] = True  # 값은 null, UI에서 ∞ 표시
            elif math.isfinite(v):
                q[name] = v
            else:
                errors[name] = f'{name} 결과가 유한하지 않음({v})'
    return q, errors


def _variant_record(image, out, dets, timing, quality, quality_errors, gt, idx, src_size):
    """변형 한 장의 결과 레코드와 GT 평가용 (정답, 예측) 쌍(없으면 None). 전체 처리와 단일 프레임 시험이 같이 쓴다."""
    vh, vw = out.shape[:2]
    det_eval, pair = None, None
    if gt is not None and idx in gt:
        g = [(c, metrics.normalize(b, src_size)) for c, b in gt[idx]]
        p = [(d['class_id'], d['confidence'], metrics.normalize(d['xyxy'], (vw, vh))) for d in dets]
        det_eval, pair = metrics.frame_eval(g, p), (g, p)
    return {'image': image, 'size': [vw, vh], 'detections': dets, 'detection_count': len(dets),
            'mean_confidence': _mean([d['confidence'] for d in dets]), 'timing': timing, 'quality': quality,
            'quality_errors': quality_errors, 'detection_eval': det_eval}, pair


def _write_jpg(path, img, quality):
    import cv2
    if not cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise OSError(f'JPEG를 쓸 수 없습니다: {path}')


def _swap_into_place(tmp, final):
    """새 캐시를 교체한다. 이전 캐시는 지우지 않고 .bak-<video_id>-<UTC 시각>으로 이름만 바꿔 보존하며, 교체 실패 시 되돌린다."""
    backup = None
    if final.exists():
        if not (final / 'result.json').is_file():
            raise FileExistsError(f'기존 폴더가 이 앱의 캐시가 아니어서 덮어쓰지 않습니다: {final}')
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        backup = final.parent / f'.bak-{final.name}-{stamp}'
        final.rename(backup)
    try:
        tmp.rename(final)
    except Exception:
        if backup is not None and not final.exists():
            backup.rename(final)
        raise
    return backup


def _summarize(frames, variants, evals):
    summary = {}
    for v in variants:
        recs = [f['variants'][v] for f in frames]
        confs = [d['confidence'] for r in recs for d in r['detections']]
        total = _mean([r['timing']['total_ms'] for r in recs])
        summary[v] = {
            'n_frames': len(recs),
            'psnr_exact_frames': sum(1 for r in recs if r['quality'].get('psnr_exact_match')),
            'quality': {m: _mean([r['quality'][m] for r in recs]) for m in metrics.QUALITY_METRICS},
            'timing': {'enhance_ms_mean': _mean([r['timing']['enhance_ms'] for r in recs]),
                       'detect_ms_mean': _mean([r['timing']['detect_ms'] for r in recs]),
                       'total_ms_mean': total, 'fps': 1000 / total if total else None},
            'detection': {'count_mean': _mean([r['detection_count'] for r in recs]), 'confidence_mean': _mean(confs)},
            'detection_eval': evals.get(v),
        }
    return summary


def _flat(s):
    out = {**s['quality'], 'count_mean': s['detection']['count_mean'], 'confidence_mean': s['detection']['confidence_mean'],
           'enhance_ms_mean': s['timing']['enhance_ms_mean'], 'detect_ms_mean': s['timing']['detect_ms_mean'],
           'total_ms_mean': s['timing']['total_ms_mean'], 'fps': s['timing']['fps']}
    ev = s['detection_eval'] or {}
    out.update({k: ev.get(k) for k in ('precision', 'recall', 'f1', 'map50', 'map50_95')})
    return out


def _deltas(summary):
    base = _flat(summary['original'])
    return {v: {k: (None if val is None or base[k] is None else val - base[k]) for k, val in _flat(s).items()}
            for v, s in summary.items() if v != 'original'}


def _process(entry, ctx, out_root, tmp, log):
    settings, models = ctx['settings'], ctx['models']
    err = check_entry_files(entry)
    if err:
        raise ValueError(err)
    probe = probe_video(entry['video_path'])
    fps = probe['fps']
    start, end = effective_segment(entry, settings)
    ts, ts_info = choose_timestamps(scan_timestamps(entry['video_path'], fps, end), fps)
    selected = [i for i, t in enumerate(ts) if start <= t < end]
    if not selected:
        raise ValueError(f'구간 {start}~{end}초에 프레임이 없습니다(영상에서 읽은 프레임 {len(ts)}개)')
    log(f'  구간 {start:g}~{end:g}s, {len(selected)}프레임 (frame_id {selected[0]}~{selected[-1]}), fps={fps:.3f}, '
        f'timestamp={ts_info["source"]}')
    if ts_info['warning']:
        log(f'  경고: {ts_info["warning"]}')
    frames, (W, H) = decode_frames(entry['video_path'], set(selected), lambda f: resize_width(f, settings['max_width']))
    first = frames[selected[0]]
    infer_size = (first.shape[1], first.shape[0])
    ref_frames, ref_reason, ref_info = _prepare_reference(entry, selected, infer_size, probe)
    gt, gt_reason = _prepare_gt(entry)

    configure_models(models, ctx['assets'], settings)  # 설정(출력 혼합/배율/SCI 가중치/YOLO conf·iou·imgsz)을 모델에 적용
    detector = models['detector']
    variant_status = {'original': {'status': 'ok', 'error': None}}
    active = ['original']
    for name in ENHANCERS:
        info = models['info'][name]
        if models['enhancers'].get(name) is not None and info['status'] == 'ok':
            variant_status[name] = {'status': 'ok', 'error': None}
            active.append(name)
        else:
            variant_status[name] = {'status': 'failed', 'error': info['error'] or '모델 로드 실패'}
    enh = {'original': None, **{n: models['enhancers'].get(n) for n in ENHANCERS}}

    for v in list(active):  # 워밍업: 측정/결과에서 제외
        try:
            for _ in range(settings['warmup']):
                _run_variant(enh[v], detector, first)
        except Exception as e:
            variant_status[v] = {'status': 'failed', 'error': f'warmup 실패: {_err(e)}'}
            active.remove(v)

    for v in VARIANTS:
        (tmp / v).mkdir(parents=True)
    records, eval_pairs = [], {v: [] for v in VARIANTS}
    q = settings['jpeg_quality']
    for n, idx in enumerate(selected):
        log(f'  frame {n + 1}/{len(selected)} (id {idx})')
        rec = {'frame_id': idx, 'timestamp_sec': ts[idx], 'variants': {}}
        name = f'f{idx:06d}.jpg'
        for v in list(active):
            try:
                out, dets, timing = _run_variant(enh[v], detector, frames[idx])
                quality, quality_errors = _quality(out, ref_frames.get(idx), ctx['iqa'], ctx['lpips'])
                _write_jpg(tmp / v / name, out, q)
            except Exception as e:
                variant_status[v] = {'status': 'failed', 'error': f'frame {idx}: {_err(e)}'}
                active.remove(v)
                for r in records:
                    r['variants'].pop(v, None)
                eval_pairs[v] = []
                log(f'  오류: {v} 실패 → 이 변형 제외: {_err(e)}')
                continue
            rec['variants'][v], pair = _variant_record(f'{v}/{name}', out, dets, timing, quality, quality_errors, gt, idx, (W, H))
            if pair is not None:
                eval_pairs[v].append(pair)
        records.append(rec)
    if 'original' not in active:
        raise RuntimeError(f'원본 변형 처리 실패: {variant_status["original"]["error"]}')

    evals = {}
    if gt is not None:
        for v in active:
            if eval_pairs[v]:
                evals[v] = metrics.evaluate_detection([g for g, _ in eval_pairs[v]], [p for _, p in eval_pairs[v]])
        if not evals:
            gt_reason = 'GT frame_id가 처리한 구간과 겹치지 않음'
    iqa_status = ctx['iqa'].status
    lp_reason = None if ctx['lpips'].available else ctx['lpips'].reason
    base_reasons = {'niqe': None if iqa_status['niqe']['available'] else iqa_status['niqe']['reason'],
                    'brisque': None if iqa_status['brisque']['available'] else iqa_status['brisque']['reason'],
                    'psnr': ref_reason, 'ssim': ref_reason, 'lpips': ref_reason or lp_reason}
    mstatus = {m: _quality_status(base_reasons[m], m, records, active) for m in metrics.QUALITY_METRICS}
    for m in ('precision', 'recall', 'f1', 'map50', 'map50_95'):
        mstatus[m] = _status(gt_reason is None and bool(evals), gt_reason or NO_EVAL_REASON)
    summary = _summarize(records, active, evals)
    partial = any(s['status'] != 'ok' for s in variant_status.values())
    return {
        'status': 'partial' if partial else 'ok', 'error': None,
        'source': {'video_path': str(entry['video_path']), 'width': W, 'height': H, 'fps': fps,
                   'frame_count_reported': probe['frame_count_reported'], 'source': entry['source'],
                   'license': entry['license'], 'selection_reason': entry['selection_reason'],
                   'reference_path': None if entry['reference_path'] is None else str(entry['reference_path']),
                   'annotation_path': None if entry['annotation_path'] is None else str(entry['annotation_path'])},
        'segment': {'start_sec': start, 'end_sec': end, 'n_frames': len(selected),
                    'first_frame_id': selected[0], 'last_frame_id': selected[-1]},
        'timestamps': ts_info,
        'tuning': tuning_of(settings, ctx['assets']),
        'evaluation_scope': {'type': 'video_summary', 'frame_selection': '구간 내 모든 프레임',
                             'n_frames': len(selected), 'first_frame_id': selected[0], 'last_frame_id': selected[-1],
                             'variants': list(active)},
        'resize': {'rule': f'폭>{settings["max_width"]}이면 비율 유지 INTER_AREA 축소(확대 없음), 모든 변형의 입력은 이 동일 프레임',
                   'max_width': settings['max_width'], 'original_size': [W, H], 'inference_size': list(infer_size),
                   'output_sizes': {v: records[0]['variants'][v]['size'] for v in active if v in records[0]['variants']}},
        'reference': ref_info, 'iqa': ctx['iqa'].describe(),
        'models': models['info'], 'variants': VARIANTS, 'variant_status': variant_status,
        'metric_status': mstatus, 'timing_scope': TIMING_SCOPE, 'limitations': LIMITATIONS,
        'detector': {'weights_sha256': models['info']['yolo']['weights_sha256'],
                     'observed_device': detector.observed_device, **models['info']['yolo'].get('config', {})},
        'frames': records, 'summary': summary, 'delta_vs_original': _deltas(summary),
    }


NO_EVAL_REASON = '평가 가능한 프레임/클래스가 없음'


def _quality_status(base_reason, metric, records, active):
    """지표별 집계 상태. 전체 불가(base_reason)/일부 미계산(partial, 계산 수/전체 수+프레임 사유)/전부 계산(ok)."""
    recs = [r['variants'][v]['quality'] | {'_err': r['variants'][v]['quality_errors'].get(metric)}
            for r in records for v in active if v in r['variants']]
    total = len(recs)
    if base_reason:
        return {'status': 'unavailable', 'reason': base_reason, 'computed': 0, 'total': total}
    exact = sum(1 for q in recs if metric == 'psnr' and q.get('psnr_exact_match'))
    computed = sum(1 for q in recs if q[metric] is not None) + exact
    errs = sorted({q['_err'] for q in recs if q['_err']})
    if computed == total:
        return {'status': 'ok', 'reason': None, 'computed': computed, 'total': total}
    why = '; '.join(errs[:3]) + (f' 외 {len(errs) - 3}건' if len(errs) > 3 else '') if errs else '계산되지 않음'
    if computed == 0:
        return {'status': 'unavailable', 'reason': why, 'computed': 0, 'total': total}
    return {'status': 'partial', 'reason': f'{computed}/{total} 프레임 계산, 나머지 미계산: {why}', 'computed': computed, 'total': total}


def process_video(entry, ctx, out_root, manifest_sha, log=print, key=None):
    """한 영상을 처리해 캐시에 기록하고 result dict를 반환한다. 실패해도 failed 결과를 기록한다(성공으로 표시하지 않음).

    key가 있으면 기본 결과 대신 .variants 아래 그 설정 조합 폴더에 기록한다(기본 결과는 건드리지 않는다).
    """
    out_root = Path(out_root)
    final = result_dir(out_root, entry['dataset_id'], entry['video_id'], key)
    tmp = final.parent / f'.tmp-{final.name}-{os.getpid()}'
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    log(f'[{entry["dataset_id"]}/{entry["video_id"]}] 처리 시작')
    head = {'schema_version': SCHEMA_VERSION, 'dataset_id': entry['dataset_id'], 'video_id': entry['video_id'],
            'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'settings': ctx['settings'], 'settings_key': key, 'manifest_sha256': manifest_sha}
    comp = identity_components(entry, ctx['settings'], ctx['assets'])
    head['identity'] = {'components': comp, 'key': sha256_text(json.dumps(comp, sort_keys=True))}
    try:
        body = _process(entry, ctx, out_root, tmp, log)
    except Exception as e:
        log(f'  실패: {_err(e)}')
        body = {'status': 'failed', 'error': _err(e), 'traceback': traceback.format_exc(limit=8), 'frames': [], 'summary': {}}
    result = _clean({**head, **body})
    text = json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False)
    (tmp / 'result.json').write_text(text, encoding='utf-8')
    backup = _swap_into_place(tmp, final)
    if backup is not None:
        log(f'  이전 캐시를 보존함(자동 삭제 안 함): {backup}')
    log(f'[{entry["dataset_id"]}/{entry["video_id"]}] 완료: status={result["status"]}')
    return result


def sha256_text(text):
    import hashlib
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def build_ctx(assets, settings, models):
    return {'settings': settings, 'assets': assets, 'models': models,
            'iqa': metrics.IqaMetrics(assets.get('iqa')), 'lpips': metrics.LpipsMetric(assets.get('lpips'))}


def _data_url(img, quality):
    import base64
    import cv2
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError('JPEG 인코딩 실패')
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode('ascii')


def run_trial(entry, ctx, frame_id, model):
    """한 frame(원본과 선택 모델)에 ctx['settings']를 실제 적용해 본다. 캐시에는 아무것도 쓰지 않는다.

    전체 처리와 같은 디코드/리사이즈/추론/지표 코드를 쓰며, 시간은 워밍업 후 1회 측정값이다.
    """
    if model not in ENHANCERS:
        raise ValueError(f'model은 {ENHANCERS} 중 하나여야 합니다: {model!r}')
    settings, models = ctx['settings'], ctx['models']
    configure_models(models, ctx['assets'], settings)
    enhancer, info = models['enhancers'].get(model), models['info'][model]
    if enhancer is None or info['status'] != 'ok':
        raise RuntimeError(f'{model} 모델을 사용할 수 없습니다: {info["error"]}')
    err = check_entry_files(entry)
    if err:
        raise ValueError(err)
    probe = probe_video(entry['video_path'])
    frames, (W, H) = decode_frames(entry['video_path'], {frame_id}, lambda f: resize_width(f, settings['max_width']))
    img = frames[frame_id]
    ref_frames, ref_reason, _ = _prepare_reference(entry, [frame_id], (img.shape[1], img.shape[0]), probe)
    gt, gt_reason = _prepare_gt(entry)
    detector, out = models['detector'], {}
    for name, enh in (('original', None), (model, enhancer)):
        for _ in range(settings['warmup']):
            _run_variant(enh, detector, img)
        res, dets, timing = _run_variant(enh, detector, img)
        quality, qerr = _quality(res, ref_frames.get(frame_id), ctx['iqa'], ctx['lpips'])
        rec, _ = _variant_record(None, res, dets, timing, quality, qerr, gt, frame_id, (W, H))
        rec['image_data_url'] = _data_url(res, settings['jpeg_quality'])
        out[name] = rec
    iqa = ctx['iqa'].status
    reasons = {'niqe': None if iqa['niqe']['available'] else iqa['niqe']['reason'],
               'brisque': None if iqa['brisque']['available'] else iqa['brisque']['reason'],
               'psnr': ref_reason, 'ssim': ref_reason,
               'lpips': ref_reason or (None if ctx['lpips'].available else ctx['lpips'].reason),
               'detection_eval': gt_reason if gt_reason else (None if frame_id in (gt or {}) else '이 프레임은 GT 평가 대상이 아님')}
    return _clean({'frame_id': frame_id, 'model': model, 'tuning': tuning_of(settings, ctx['assets']),
                   'model_config': info.get('config'), 'original': out['original'], 'result': out[model],
                   'unavailable_reasons': reasons,
                   'evaluation_scope': {'type': 'single_frame', 'frame_id': frame_id, 'n_frames': 1,
                                        'note': '한 프레임 시험이며 영상 전체 평가가 아님. 시간은 워밍업 후 1회 측정'}})


def run_process(manifest_path, assets_path, out_root, video_id=None, dataset_id=None, overrides=None, force=False,
                log=print):
    """manifest의 영상들을 처리한다. [(dataset_id, video_id, status, error)]를 반환한다."""
    settings = {**DEFAULT_SETTINGS, **(overrides or {})}
    validate_settings(settings)
    entries = load_manifest(manifest_path)
    entries = [e for e in entries if (video_id is None or e['video_id'] == video_id)
               and (dataset_id is None or e['dataset_id'] == dataset_id)]
    if not entries:
        raise ValueError('조건에 맞는 manifest 항목이 없습니다')
    assets = load_assets_config(assets_path)
    manifest_sha = sha256_file(manifest_path)
    pending, results = [], []
    for e in entries:
        st = cache_state(e, out_root, assets, settings)
        if st['state'] == 'ok' and not force:
            log(f'[{e["dataset_id"]}/{e["video_id"]}] 캐시 최신: 건너뜀(--force로 재처리)')
            results.append((e['dataset_id'], e['video_id'], 'ok', None))
        else:
            pending.append(e)
    if pending:
        log('모델 로딩 중(다운로드 없음, 로컬 assets만 사용)')
        models = load_models(assets, settings)
        for name, info in models['info'].items():
            log(f'  모델 {name}: {info["status"]}' + (f' - {info["error"]}' if info['error'] else ''))
        if models['detector'] is None:
            raise RuntimeError(f'YOLO 탐지기를 불러올 수 없어 처리할 수 없습니다: {models["info"]["yolo"]["error"]}')
        ctx = build_ctx(assets, settings, models)
        for m, st in ctx['iqa'].status.items():
            if not st['available']:
                log(f'  지표 {m} 사용 불가: {st["reason"]}')
        for e in pending:
            r = process_video(e, ctx, out_root, manifest_sha, log)
            results.append((e['dataset_id'], e['video_id'], r['status'], r['error']))
    return results
