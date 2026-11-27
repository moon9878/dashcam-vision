"""localhost 전용 stdlib HTTP 서버: 캐시된 결과를 UI에 제공한다.

재생은 캐시만 읽는다. 추론은 사용자가 '현재 프레임으로 시험'/'전체 구간 다시 처리'를 눌렀을 때만 실행하며, 한 번에 한 작업만
허용한다. 이 요청은 등록된 영상 ID와 검증된 설정값(숫자/고정 선택지/등록된 가중치 라벨)만 받고 경로나 명령은 받지 않는다.
"""
import csv
import io
import json
import os
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import experiment, metrics
from .manifest import check_entry_files, check_id, load_manifest, sha256_file
from .models import (BLEND_RANGE, ESRGAN_SCALES, YOLO_DEFAULTS, YOLO_IMGSZ, YOLO_RANGES, assets_fingerprint, default_model_settings,
                     default_sci_weights, load_assets_config, load_models, sci_weight_options)
from .pipeline import (KEY_RE, VARIANTS_DIR, build_ctx, cache_state, process_video, read_result, run_trial, tuning_of, variant_dir,
                       variant_settings, video_dir)

WEB_DIR = Path(__file__).resolve().parent / 'web'
SCRIPTS = {'/trends.js': 'trends.js', '/unified.js': 'unified.js'}   # 통합 화면 스크립트(고정 경로만 제공)
FINAL_VIEW = '/?view=final'   # 예전 최종 실험 주소(/experiment/)는 통합 화면의 최종 실험 선택으로 보낸다
SEGMENT_RE = re.compile(r'[A-Za-z0-9_][A-Za-z0-9._-]*')
HOST = '127.0.0.1'
MAX_BODY = 64 * 1024
TUNING_COLUMNS = ['settings_key', 'model_settings', 'detector_settings', 'evaluation_scope']
FRAME_COLUMNS = ['dataset_id', 'video_id', 'frame_id', 'timestamp_sec', 'variant', 'width', 'height', 'detection_count',
                 'mean_confidence', 'enhance_ms', 'detect_ms', 'total_ms', *metrics.QUALITY_METRICS,
                 'tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'delta_niqe', 'delta_brisque', 'delta_detection_count',
                 'delta_total_ms', 'psnr_exact_match', 'unavailable_reasons', *TUNING_COLUMNS]
SUMMARY_COLUMNS = ['dataset_id', 'video_id', 'variant', 'n_frames', 'psnr_exact_frames', 'niqe', 'brisque', 'psnr', 'ssim', 'lpips',
                   'count_mean', 'confidence_mean', 'enhance_ms_mean', 'detect_ms_mean', 'total_ms_mean', 'fps',
                   'precision', 'recall', 'f1', 'map50', 'map50_95', *TUNING_COLUMNS]


class HttpError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


class Context:
    def __init__(self, manifest, assets, output, extra_outputs=()):
        self.manifest, self.assets_path, self.output = Path(manifest), Path(assets), Path(output).resolve()
        self.extra_outputs = [Path(p).resolve() for p in extra_outputs]  # 추가 결과 폴더(읽기 우선 탐색, 기존 결과는 그대로 둔다)
        self.scenes_path = self.manifest.with_suffix('.scenes.json')
        self.runtime = Runtime(self)

    def root_for(self, dataset_id, video_id):
        """영상의 결과가 들어 있는 폴더. 처리 결과가 없으면 기본 output(새 결과는 여기에 저장)."""
        for root in [self.output, *self.extra_outputs]:
            try:
                if (video_dir(root, dataset_id, video_id) / 'result.json').is_file():
                    return root
            except ValueError:
                pass
        return self.output

    def scenes(self):
        """추천 장면: manifest 옆의 <manifest>.scenes.json(영상 ID로 manifest 항목을 참조). 없으면 빈 목록.

        dataset_sources: {dataset_id: 짧은 출처 표기}. 데이터셋 선택 목록에 'roadscapes — 출처'처럼 표시만 한다(결과에 영향 없음).
        """
        if not self.scenes_path.is_file():
            return {'featured': None, 'scenes': [], 'resolution_pairs': [], 'dataset_sources': {}, 'error': None}
        try:
            data = json.loads(self.scenes_path.read_text(encoding='utf-8-sig'))
            ids = {(e['dataset_id'], e['video_id']) for e in self.entries()}
            out = {'featured': None, 'scenes': [], 'resolution_pairs': [], 'dataset_sources': {}, 'error': None}
            ref_ok = lambda r: isinstance(r, dict) and (r.get('dataset_id'), r.get('video_id')) in ids
            for sc in data.get('scenes', []):
                if ref_ok(sc) and isinstance(sc.get('frame_id'), int):
                    out['scenes'].append({k: sc.get(k) for k in ('id', 'kind', 'title', 'dataset_id', 'video_id', 'model', 'frame_id', 'note')})
            f = data.get('featured')
            if ref_ok(f):
                out['featured'] = {k: f.get(k) for k in ('dataset_id', 'video_id', 'model', 'frame_id')}
            for pr in data.get('resolution_pairs', []):
                if isinstance(pr, dict) and ref_ok(pr.get('a')) and ref_ok(pr.get('b')):
                    out['resolution_pairs'].append({'a': pr['a'], 'b': pr['b']})
            known = {d for d, _ in ids}
            src = data.get('dataset_sources') or {}
            if isinstance(src, dict):
                out['dataset_sources'] = {d: v.strip()[:80] for d, v in src.items() if d in known and isinstance(v, str) and v.strip()}
            return out
        except Exception as e:
            return {'featured': None, 'scenes': [], 'resolution_pairs': [], 'dataset_sources': {}, 'error': f'{type(e).__name__}: {e}'}

    def entries(self):
        return load_manifest(self.manifest)  # 요청마다 다시 읽어 새 manifest를 반영한다

    def find(self, dataset_id, video_id):
        check_id('dataset_id', dataset_id)
        check_id('video_id', video_id)
        for e in self.entries():
            if e['dataset_id'] == dataset_id and e['video_id'] == video_id:
                return e
        raise HttpError(404, f'manifest에 없는 영상: {dataset_id}/{video_id}')

    def videos(self):
        try:
            entries = self.entries()
        except Exception as e:
            return {'videos': [], 'manifest_error': f'{type(e).__name__}: {e}'}
        try:
            assets, assets_error = load_assets_config(self.assets_path), None
        except Exception as e:
            assets, assets_error = {}, f'{type(e).__name__}: {e}'
        out = []
        for e in entries:
            state = cache_state(e, self.root_for(e['dataset_id'], e['video_id']), assets)
            if assets_error and state['state'] not in ('not_processed', 'invalid_cache'):
                state = {'state': 'stale', 'reasons': ['assets'], 'error': f'assets config 오류: {assets_error}'}
            out.append({'dataset_id': e['dataset_id'], 'video_id': e['video_id'], 'source': e['source'],
                        'license': e['license'], 'selection_reason': e['selection_reason'],
                        'has_reference': e['reference_path'] is not None, 'has_annotation': e['annotation_path'] is not None,
                        'file_error': check_entry_files(e), **state})
        return {'videos': out, 'manifest_error': None, 'assets_error': assets_error}

    def assets(self):
        try:
            return load_assets_config(self.assets_path)
        except Exception as e:
            raise HttpError(500, f'assets config 오류: {e}') from None

    def result(self, dataset_id, video_id, allow_stale=False, key=None):
        """key=None/'default'면 기본 설정 결과, 16자리 hex면 .variants의 그 설정 조합 결과."""
        key = None if key in (None, '', 'default') else key
        if key is not None and not KEY_RE.fullmatch(key):
            raise ValueError('settings_key 형식이 올바르지 않습니다')
        entry = self.find(dataset_id, video_id)
        assets = self.assets()
        state = cache_state(entry, self.root_for(dataset_id, video_id), assets, key=key)
        if state['state'] == 'not_processed':
            raise HttpError(404, '처리된 캐시가 없습니다: CLI로 process를 실행하세요' if key is None
                            else '이 설정 조합의 처리 결과가 없습니다: 전체 구간 다시 처리를 실행하세요')
        if state['state'] == 'invalid_cache':
            raise HttpError(500, f'캐시를 읽을 수 없습니다: {state["error"]}')
        if state['state'] == 'stale' and not allow_stale:
            raise HttpError(409, f'캐시가 오래되었습니다(stale: {", ".join(state["reasons"])}): 다시 process하세요')
        result = read_result(self.root_for(dataset_id, video_id), dataset_id, video_id, key)
        result['cache_state'] = state
        result['settings_key'] = key or 'default'
        result['tuning'] = tuning_of(result['settings'], assets)
        if 'evaluation_scope' not in result and result.get('segment'):  # 이전 버전 캐시: 구간으로 복원
            sg = result['segment']
            result['evaluation_scope'] = {'type': 'video_summary', 'frame_selection': '구간 내 모든 프레임',
                                          'n_frames': sg['n_frames'], 'first_frame_id': sg['first_frame_id'],
                                          'last_frame_id': sg['last_frame_id'], 'variants': list(result.get('summary', {}))}
        # source/license/selection_reason은 처리 결과에 영향을 주지 않으므로 identity 대신 현재 manifest 값으로 덮어써 목록과 어긋나지 않게 한다
        recorded = {k: result.get('source', {}).get(k) for k in ('source', 'license', 'selection_reason')}
        current = {k: entry[k] for k in recorded}
        result.setdefault('source', {}).update(current)
        result['source_metadata'] = {'origin': 'current manifest', 'changed_since_processing': recorded != current,
                                     'recorded_at_processing': recorded}
        return result


def _check_keys(body, allowed):
    if not isinstance(body, dict):
        raise HttpError(400, '요청 본문은 JSON 객체여야 합니다')
    extra = set(body) - allowed
    if extra:
        raise HttpError(400, f'허용되지 않는 요청 필드: {sorted(extra)[0]}')


def _frame_id(v):
    if isinstance(v, bool) or not isinstance(v, int):
        raise HttpError(400, 'frame_id는 정수여야 합니다')
    return v


class Runtime:
    """설정 시험(단일 프레임)과 전체 구간 재처리. CPU 추론은 한 번에 하나만 실행한다(active)."""

    def __init__(self, ctx):
        self.ctx, self.state_lock, self.load_lock = ctx, threading.Lock(), threading.Lock()
        self.active, self.jobs, self._pipe, self._pipe_key = None, {}, None, None

    # --- 모델 로딩(처음 한 번, 서버 시작 시에는 하지 않는다) ---
    def _pipeline(self, settings, assets):
        key = json.dumps([settings['torch_threads'], settings['device'], assets_fingerprint(assets)], sort_keys=True)
        with self.load_lock:
            if self._pipe is None or self._pipe_key != key:
                models = load_models(assets, settings)
                if models['detector'] is None:
                    raise RuntimeError(f'YOLO 탐지기를 불러올 수 없습니다: {models["info"]["yolo"]["error"]}')
                self._pipe, self._pipe_key = build_ctx(assets, settings, models), key
            return self._pipe

    def _claim(self, what):
        with self.state_lock:
            if self.active is not None:
                return False
            self.active = what
            return True

    def _release(self):
        with self.state_lock:
            self.active = None

    def _prepare(self, body, extra_keys):
        _check_keys(body, {'dataset_id', 'video_id', 'settings'} | extra_keys)
        ds, vid = body.get('dataset_id'), body.get('video_id')
        entry = self.ctx.find(ds, vid)  # manifest에 등록된 영상만
        base = self.ctx.result(ds, vid)  # 기본 결과가 있고 최신(stale 아님)이어야 설정 기준이 된다
        if base['status'] == 'failed':
            raise HttpError(409, '기본 결과가 실패 상태입니다: 먼저 기본 처리를 성공시키세요')
        assets = self.ctx.assets()
        try:
            settings, key, norm = variant_settings(base['settings'], assets, body.get('settings'))
        except ValueError as e:
            raise HttpError(400, str(e)) from None
        return entry, base, assets, settings, key, norm

    # --- 현재 프레임 시험 ---
    def trial(self, body):
        entry, base, assets, settings, key, _ = self._prepare(body, {'frame_id', 'model'})
        fid, model = _frame_id(body.get('frame_id')), body.get('model')
        seg = base['segment']
        if not seg['first_frame_id'] <= fid <= seg['last_frame_id']:
            raise HttpError(400, f'frame_id {fid}는 처리 구간({seg["first_frame_id"]}~{seg["last_frame_id"]}) 밖입니다')
        if model not in ('zerodce', 'sci', 'realesrgan'):
            raise HttpError(400, 'model은 zerodce|sci|realesrgan')
        if not self._claim('trial'):
            raise HttpError(409, '다른 작업(시험 또는 전체 재처리)이 실행 중입니다. 끝난 뒤 다시 시도하세요')
        try:
            t0 = time.perf_counter()
            pipe = self._pipeline(settings, assets)   # 첫 요청(또는 스레드/assets 변경)일 때만 모델 로딩
            load_sec = time.perf_counter() - t0
            out = run_trial(entry, {**pipe, 'settings': settings}, fid, model)
        except (ValueError, FileNotFoundError) as e:
            raise HttpError(400, str(e)) from None
        except Exception as e:
            raise HttpError(500, f'시험 실행 실패: {type(e).__name__}: {e}') from None
        finally:
            self._release()
        rec = next(f for f in base['frames'] if f['frame_id'] == fid)
        wall = time.perf_counter() - t0
        # 대기 시간 분해: 모델 실행(원본 탐지 + 선택 모델 개선·탐지, 워밍업 제외 1회 측정) / 모델 로딩 / 나머지(디코드·워밍업·지표·JPEG 인코딩)
        model_ms = sum(out[k]['timing']['total_ms'] for k in ('original', 'result'))
        return {**out, 'dataset_id': entry['dataset_id'], 'video_id': entry['video_id'], 'timestamp_sec': rec['timestamp_sec'],
                'settings_key': key or 'default', 'wall_sec': wall,
                'wait_breakdown': {'model_run_ms': model_ms, 'model_load_sec': load_sec, 'total_wait_sec': wall,
                                   'note': 'model_run_ms=원본 탐지+선택 모델 개선·탐지(워밍업 제외 1회). total_wait_sec는 모델 로딩·영상 디코드·워밍업·지표 계산·이미지 인코딩 포함'}}

    # --- 전체 구간 다시 처리 ---
    def start_job(self, body):
        entry, base, assets, settings, key, _ = self._prepare(body, set())
        if key is None:
            return {'state': 'reused', 'key': 'default', 'message': '기본 설정과 같아 기존 기본 결과를 그대로 사용합니다'}
        st = cache_state(entry, self.ctx.root_for(entry['dataset_id'], entry['video_id']), assets, key=key)
        if st['state'] == 'ok':
            return {'state': 'reused', 'key': key, 'message': '같은 설정의 완료된 결과가 있어 재사용합니다'}
        with self.state_lock:
            a = self.active
            if isinstance(a, dict):
                if (a['dataset_id'], a['video_id'], a['key']) == (entry['dataset_id'], entry['video_id'], key):
                    return {**a, 'duplicate': True, 'message': '같은 설정의 처리가 이미 실행 중입니다'}
            if a is not None:
                raise HttpError(409, '다른 작업(시험 또는 전체 재처리)이 실행 중입니다. 끝난 뒤 다시 시도하세요')
            job = {'id': uuid.uuid4().hex[:12], 'dataset_id': entry['dataset_id'], 'video_id': entry['video_id'], 'key': key,
                   'state': 'running', 'phase': '모델 준비', 'progress': {'done': 0, 'total': base['segment']['n_frames']},
                   'error': None, 'result_status': None, 'started': time.time(), 'finished': None, 'log_tail': []}
            self.active = self.jobs[job['id']] = job
            for old in sorted(self.jobs.values(), key=lambda j: j['started'])[:-20]:
                self.jobs.pop(old['id'], None)
        threading.Thread(target=self._run, args=(job, entry, settings, assets), daemon=True).start()
        return dict(job)

    def _set(self, job, **kv):
        with self.state_lock:
            job.update(kv)

    def _run(self, job, entry, settings, assets):
        def log(msg):
            m = re.search(r'frame (\d+)/(\d+)', msg)
            with self.state_lock:
                if m:
                    job['phase'] = '처리 중'
                    job['progress'] = {'done': int(m.group(1)), 'total': int(m.group(2))}
                job['log_tail'] = (job['log_tail'] + [msg.strip()])[-8:]
        try:
            ctx = {**self._pipeline(settings, assets), 'settings': settings}
            r = process_video(entry, ctx, self.ctx.root_for(entry['dataset_id'], entry['video_id']), sha256_file(self.ctx.manifest), log, key=job['key'])
            model_ms = 0.0
            for f in r.get('frames') or []:   # 저장된 프레임별 모델 실행 시간(워밍업 제외) 합계
                model_ms += sum((v.get('timing') or {}).get('total_ms') or 0 for v in f.get('variants', {}).values())
            self._set(job, state='done' if r['status'] in ('ok', 'partial') else 'failed', result_status=r['status'], error=r['error'],
                      model_run_sec=model_ms / 1000)
        except Exception as e:
            self._set(job, state='failed', error=f'{type(e).__name__}: {e}')
        finally:
            self._set(job, finished=time.time(), phase='종료')
            self._release()

    def active_job(self):
        with self.state_lock:
            return dict(self.active) if isinstance(self.active, dict) else ({'state': 'trial'} if self.active else None)

    def job(self, job_id):
        with self.state_lock:
            j = self.jobs.get(job_id)
            if j is None:
                return None
            j = dict(j)
        j['elapsed_sec'] = (j['finished'] or time.time()) - j['started']   # 전체 대기(모델 로딩·디코드·지표·저장 포함)
        return j

    # --- 저장된 설정 조합 결과 목록 ---
    def variants(self, dataset_id, video_id):
        entry = self.ctx.find(dataset_id, video_id)
        assets, base = self.ctx.assets(), self.ctx.root_for(entry['dataset_id'], entry['video_id'])
        root = base / VARIANTS_DIR / entry['dataset_id'] / entry['video_id']
        out = []
        for d in (root.iterdir() if root.is_dir() else []):
            if not KEY_RE.fullmatch(d.name) or not (d / 'result.json').is_file():
                continue
            try:
                r = read_result(base, dataset_id, video_id, d.name)
                st = cache_state(entry, base, assets, key=d.name)
                out.append({'key': d.name, 'status': r.get('status'), 'state': st['state'], 'created_at': r.get('created_at'),
                            'tuning': tuning_of(r['settings'], assets)})
            except Exception as e:
                out.append({'key': d.name, 'status': None, 'state': 'invalid_cache', 'error': str(e), 'created_at': None, 'tuning': None})
        return {'variants': sorted(out, key=lambda v: v['created_at'] or '', reverse=True)}

    def tuning_schema(self):
        assets = self.ctx.assets()
        opts, default = sci_weight_options(assets), default_sci_weights(assets)
        return {'defaults': {'model_settings': default_model_settings(assets), 'yolo': dict(YOLO_DEFAULTS)},
                'ranges': {'blend': list(BLEND_RANGE), 'esrgan_scales': list(ESRGAN_SCALES), 'imgsz': list(YOLO_IMGSZ),
                           'conf': list(YOLO_RANGES['conf'][:2]), 'iou': list(YOLO_RANGES['iou'][:2])},
                'sci_weights': [{'label': k, 'file': v.name, 'default': k == default} for k, v in opts.items()],
                # 화면에서 바꿀 수 없는 탐지 조건(predict에 conf/iou/imgsz/device만 넘기므로 나머지는 Ultralytics 기본값)
                'yolo_fixed': {'weights': 'yolo26n.pt', 'device': 'cpu', 'classes': 'COCO 80개 전체(필터 없음)',
                               'max_det': '300 (Ultralytics 기본값)', 'half': 'False (FP32)'}}


def _fmt(v):
    return '' if v is None else v


def _reasons(result, r):
    """프레임 한 행에서 값이 비어 있는 지표의 사유를 'metric: 사유' 목록으로 만든다."""
    ms, errs, q, out = result['metric_status'], r.get('quality_errors') or {}, r['quality'], []
    for m in metrics.QUALITY_METRICS:
        if q[m] is None:
            if m == 'psnr' and q.get('psnr_exact_match'):
                out.append('psnr: 완전 일치(∞)')
            else:
                out.append(f'{m}: {errs.get(m) or (ms.get(m) or {}).get("reason") or "값 없음"}')
    ev = r['detection_eval']
    if ev is None:
        st = ms.get('precision') or {}
        out.append(f'detection_eval: {st.get("reason") if st.get("status") != "ok" else "이 프레임은 GT 평가 대상이 아님"}')
    else:
        out += [f'{k}: 정의 안 됨(분모 0)' for k in ('precision', 'recall', 'f1') if ev.get(k) is None]
    return ' | '.join(out)


def _tuning_cells(result, scope_kind):
    """CSV 행에 붙이는 설정 열: 설정 키, 모델 설정, 탐지 설정, 평가 범위."""
    t, sc = result.get('tuning') or {}, result.get('evaluation_scope') or {}
    ms = ';'.join(f'{m}.{k}={v}' for m, vals in (t.get('model_settings') or {}).items() for k, v in vals.items())
    det = ';'.join(f'{k}={v}' for k, v in (t.get('yolo') or {}).items())
    rng = f'frames {sc.get("first_frame_id")}-{sc.get("last_frame_id")} ({sc.get("n_frames")} frames)'
    return [result.get('settings_key') or 'default', ms, det, f'{scope_kind}: {rng}']


def _flatten(prefix, value, rows):
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f'{prefix}.{k}' if prefix else str(k), v, rows)
    elif isinstance(value, list) and any(isinstance(x, (dict, list)) for x in value):
        for i, v in enumerate(value):
            _flatten(f'{prefix}[{i}]', v, rows)
    else:
        rows.append([prefix, json.dumps(value, ensure_ascii=False) if isinstance(value, list) else _fmt(value)])


def settings_csv(result):
    """처리 설정/모델·장치·weights hash/리사이즈/타이밍 범위/IQA 옵션/참조 probe를 key,value로 내보낸다."""
    rows = [['dataset_id', result['dataset_id']], ['video_id', result['video_id']], ['status', result['status']]]
    rows.append(['settings_key', result.get('settings_key') or 'default'])
    for key in ('tuning', 'evaluation_scope', 'settings', 'detector', 'segment', 'timestamps', 'resize', 'reference', 'iqa', 'models', 'timing_scope',
                'variant_status', 'metric_status'):
        _flatten(key, result.get(key), rows)
    rows.append(['identity.key', (result.get('identity') or {}).get('key')])
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(['key', 'value'])
    w.writerows(rows)
    return buf.getvalue()


def frames_csv(result):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(FRAME_COLUMNS)
    for f in result['frames']:
        base = f['variants'].get('original')
        for v, r in f['variants'].items():
            ev, q = r['detection_eval'] or {}, r['quality']

            def delta(a, b):
                return None if a is None or b is None or v == 'original' else a - b
            w.writerow([_fmt(x) for x in [
                result['dataset_id'], result['video_id'], f['frame_id'], f['timestamp_sec'], v, *r['size'],
                r['detection_count'], r['mean_confidence'], r['timing']['enhance_ms'], r['timing']['detect_ms'],
                r['timing']['total_ms'], *(q[m] for m in metrics.QUALITY_METRICS),
                ev.get('tp'), ev.get('fp'), ev.get('fn'), ev.get('precision'), ev.get('recall'), ev.get('f1'),
                delta(q['niqe'], base and base['quality']['niqe']), delta(q['brisque'], base and base['quality']['brisque']),
                delta(r['detection_count'], base and base['detection_count']),
                delta(r['timing']['total_ms'], base and base['timing']['total_ms']),
                q.get('psnr_exact_match'), _reasons(result, r), *_tuning_cells(result, 'per_frame')]])
    return buf.getvalue()


def summary_csv(result):
    """영상 요약. 계산하지 못한 지표는 빈 칸 대신 'N/A: 사유'로 적는다."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(SUMMARY_COLUMNS)
    for v, s in result['summary'].items():
        ev = s['detection_eval'] or {}
        flat = {**s['quality'], 'count_mean': s['detection']['count_mean'], 'confidence_mean': s['detection']['confidence_mean'],
                **s['timing'], **{k: ev.get(k) for k in ('precision', 'recall', 'f1', 'map50', 'map50_95')}}
        row = [result['dataset_id'], result['video_id'], v, s['n_frames'], s.get('psnr_exact_frames')]
        for col in SUMMARY_COLUMNS[5:-len(TUNING_COLUMNS)]:
            val = flat.get(col)
            reason = (result['metric_status'].get(col) or {}).get('reason')
            if val is None and col == 'psnr' and s.get('psnr_exact_frames') == s['n_frames']:
                reason = '완전 일치(∞)'
            elif val is not None and reason:
                reason = None
            row.append(f'N/A: {reason}' if val is None and reason else _fmt(val))
        w.writerow([*row, *_tuning_cells(result, 'video_summary')])
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    ctx = None
    server_version = 'nightdemo'

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype, extra=None):
        if isinstance(body, str):
            body = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200, extra=None):
        self._send(code, json.dumps(obj, ensure_ascii=False, allow_nan=False), 'application/json; charset=utf-8', extra)

    def _host_ok(self):
        host = (self.headers.get('Host') or '').rsplit(':', 1)[0].strip('[]')
        return host in ('127.0.0.1', 'localhost', '::1')

    def do_GET(self):
        try:
            if not self._host_ok():
                raise HttpError(403, '허용되지 않은 Host')
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path in ('/', '/index.html'):
                self._send(200, (WEB_DIR / 'index.html').read_bytes(), 'text/html; charset=utf-8')
            elif url.path in SCRIPTS:
                self._send(200, (WEB_DIR / SCRIPTS[url.path]).read_bytes(), 'text/javascript; charset=utf-8')
            elif url.path == '/favicon.ico':
                self._send(204, b'', 'image/x-icon')
            elif url.path == '/api/scenes':
                self._json(self.ctx.scenes())
            elif url.path == '/api/videos':
                self._json(self.ctx.videos())
            elif url.path == '/api/result':
                self._json(self.ctx.result(q.get('dataset_id', ''), q.get('video_id', ''), q.get('allow_stale') == '1',
                                           q.get('settings_key')))
            elif url.path == '/api/tuning':
                self._json(self.ctx.runtime.tuning_schema())
            elif url.path == '/api/variants':
                self._json(self.ctx.runtime.variants(q.get('dataset_id', ''), q.get('video_id', '')))
            elif url.path == '/api/jobs' and 'id' not in q:
                self._json({'active': self.ctx.runtime.active_job()})
            elif url.path == '/api/jobs':
                job = self.ctx.runtime.job(q.get('id', ''))
                if job is None:
                    raise HttpError(404, '없는 작업(서버를 다시 시작하면 작업 목록은 사라집니다)')
                self._json(job)
            elif url.path == '/api/export':
                self._export(q)
            elif url.path.startswith('/cache/'):
                self._image(url.path[len('/cache/'):])
            elif url.path == '/api/experiment':
                self._json(experiment.api_payload(self.ctx.manifest))
            elif url.path == '/api/experiment/frames':
                self._json(experiment.frame_series(self.ctx.manifest, q.get('clip_id', '')))
            elif url.path in ('/experiment', '/experiment/'):
                self._send(302, b'', 'text/plain; charset=utf-8', {'Location': FINAL_VIEW})
            elif url.path.startswith('/experiment/'):
                self._experiment_file(url.path[len('/experiment/'):])
            else:
                raise HttpError(404, '없는 경로')
        except experiment.ExperimentError as e:
            self._json({'error': e.message}, e.code, e.headers)
        except HttpError as e:
            self._json({'error': e.message}, e.code)
        except ValueError as e:
            self._json({'error': str(e)}, 400)
        except Exception as e:
            self._json({'error': f'{type(e).__name__}: {e}'}, 500)

    def _experiment_file(self, rel):
        """저장된 최종 실험 결과(읽기 전용). MP4는 단일 bytes Range를 지원하고 고정 크기 조각으로 전송한다."""
        root, reason = experiment.load_root(self.ctx.manifest)
        if root is None:
            raise HttpError(404, reason)
        path, ctype, extra = experiment.resolve_file(root, rel)
        is_mp4 = path.suffix == '.mp4'
        f = path.open('rb')   # 헤더 전에 열어 두어 열기 실패는 JSON 오류로 응답
        try:
            size = os.fstat(f.fileno()).st_size
            rng = experiment.parse_range(self.headers.get('Range'), size) if is_mp4 else None
            start, end = rng or (0, size - 1)
            length = end - start + 1 if size else 0
            self.send_response(206 if rng else 200)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(length))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            if is_mp4:
                self.send_header('Accept-Ranges', 'bytes')
            if rng:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            for k, v in extra.items():
                self.send_header(k, v)
            self.end_headers()
            try:
                experiment.copy_range(f, self.wfile, start, length)
            except OSError:   # BrokenPipe/ConnectionReset(브라우저 탐색·중단) 포함: 헤더를 이미 보냈으므로 JSON을 다시 쓰지 않는다
                self.close_connection = True
        finally:
            f.close()

    def _origin_ok(self):
        origin = self.headers.get('Origin')
        if origin is None:  # 브라우저의 교차 출처 요청에는 항상 Origin이 붙는다
            return True
        port = self.server.server_address[1]
        return origin in (f'http://127.0.0.1:{port}', f'http://localhost:{port}', f'http://[::1]:{port}')

    def do_POST(self):
        try:
            if not self._host_ok():
                raise HttpError(403, '허용되지 않은 Host')
            path = urlparse(self.path).path
            if path not in ('/api/trial', '/api/jobs'):
                raise HttpError(405, '허용되지 않은 요청입니다')
            if not self._origin_ok():
                raise HttpError(403, '허용되지 않은 Origin')
            if not (self.headers.get('Content-Type') or '').lower().startswith('application/json'):
                raise HttpError(415, 'Content-Type은 application/json이어야 합니다')
            try:
                length = int(self.headers.get('Content-Length') or '')
            except ValueError:
                raise HttpError(411, 'Content-Length가 필요합니다') from None
            if not 0 <= length <= MAX_BODY:
                raise HttpError(413, f'요청 본문은 {MAX_BODY}바이트 이하여야 합니다')
            try:
                body = json.loads(self.rfile.read(length).decode('utf-8'))
            except (ValueError, UnicodeDecodeError):
                raise HttpError(400, '요청 본문이 올바른 JSON이 아닙니다') from None
            rt = self.ctx.runtime
            self._json(rt.trial(body) if path == '/api/trial' else rt.start_job(body), 200)
        except HttpError as e:
            self._json({'error': e.message}, e.code)
        except ValueError as e:
            self._json({'error': str(e)}, 400)
        except Exception as e:
            self._json({'error': f'{type(e).__name__}: {e}'}, 500)

    def do_PUT(self):
        self._json({'error': '허용되지 않은 요청입니다'}, 405)

    do_DELETE = do_PUT

    def _export(self, q):
        result = self.ctx.result(q.get('dataset_id', ''), q.get('video_id', ''), q.get('allow_stale') == '1', q.get('settings_key'))
        scope, name = q.get('scope', 'json'), f'{result["dataset_id"]}_{result["video_id"]}'
        if result['settings_key'] != 'default':
            name += f'_{result["settings_key"]}'
        if scope == 'frames':
            self._send(200, frames_csv(result), 'text/csv; charset=utf-8',
                       {'Content-Disposition': f'attachment; filename="{name}_frames.csv"'})
        elif scope == 'summary':
            self._send(200, summary_csv(result), 'text/csv; charset=utf-8',
                       {'Content-Disposition': f'attachment; filename="{name}_summary.csv"'})
        elif scope == 'settings':
            self._send(200, settings_csv(result), 'text/csv; charset=utf-8',
                       {'Content-Disposition': f'attachment; filename="{name}_settings.csv"'})
        elif scope == 'json':
            self._send(200, json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False), 'application/json; charset=utf-8',
                       {'Content-Disposition': f'attachment; filename="{name}.json"'})
        else:
            raise HttpError(400, 'scope는 frames|summary|settings|json')

    def _image(self, rel):
        parts = unquote(rel).split('/')
        # 기본 결과: <dataset>/<video>/<variant>/<file>, 설정 조합 결과: <dataset>/<video>/<key>/<variant>/<file>
        if len(parts) not in (4, 5) or not all(SEGMENT_RE.fullmatch(p) and p not in ('.', '..') for p in parts) \
                or not parts[-1].endswith('.jpg') or (len(parts) == 5 and not KEY_RE.fullmatch(parts[2])):
            raise HttpError(404, '허용되지 않은 캐시 경로')
        try:
            # 실제 output root 하위인지 검사(심볼릭 링크 탈출 거부)
            out_root = self.ctx.root_for(parts[0], parts[1])
            base = video_dir(out_root, parts[0], parts[1]) if len(parts) == 4 else variant_dir(out_root, parts[0], parts[1], parts[2])
            root = base.resolve()
        except ValueError:
            raise HttpError(404, '허용되지 않은 캐시 경로') from None
        path = (base / parts[-2] / parts[-1]).resolve()
        if root not in path.parents or not path.is_file():
            raise HttpError(404, '없는 파일')
        self._send(200, path.read_bytes(), 'image/jpeg')


def make_server(manifest, assets, output, port, extra_outputs=()):
    """127.0.0.1에만 바인딩한다(호스트 인자를 받지 않음)."""
    handler = type('BoundHandler', (Handler,), {'ctx': Context(manifest, assets, output, extra_outputs)})
    return ThreadingHTTPServer((HOST, port), handler)


def serve(manifest, assets, output, port=8765, extra_outputs=()):
    server = make_server(manifest, assets, output, port, extra_outputs)
    print(f'http://{HOST}:{server.server_address[1]}/ 에서 캐시 재생 중(처리는 CLI process로 수행, Ctrl+C로 종료)')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
