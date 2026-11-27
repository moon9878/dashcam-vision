"""합성 화질 열화 7종 × 깨끗한 주간 참조 소스 2개(14 클립)에 단일·2차·교차 체인 모델을 실제 추론·평가하는 실험 runner(CPU).

입력(읽기 전용): 기존 실험 root의 results/inputs_manifest.json 중 reference_type=synthetic 클립의 reference_dir(깨끗한 참조 PNG).
  참조 PNG는 H.264 주간 영상을 디코드·640×360으로 축소한 '열화 합성 전 참조 원본'이며 무손실 원본이 아니다.
출력(새 root만): <output>/results/ 아래 클립 폴더·PNG·MP4·frames/summary/run_metadata·report.html, results/detection/(YOLO).
  기존 결과 파일은 덮어쓰지 않는다(클립 폴더·집계 파일은 .bak-* 로 옮겨 보존).

원칙
- 열화는 깨끗한 참조에서만 만든다: low = uint8(rint(255·0.35·(ref/255)^2.2)) 후 조건별 연산(lowlight 다음 op 순서).
  모델 입력은 그 열화 배열뿐이며 깨끗한 참조는 FR 지표(PSNR/SSIM/LPIPS)·탐지 비교에만 쓴다.
- 체인은 METHOD_DEFS에 명시한다. 각 단계 입력은 부모 단계의 메모리 uint8 출력 객체 그대로다(PNG/JPEG/MP4 경유 없음).
  교차 체인(zerodce_sci, sci_zerodce)은 같은 클립의 zerodce_p1/sci_p1 출력 배열을 그대로 재사용한다(같은 해시).
  input_sha256 == 부모 output_sha256을 프레임마다 검증한다.
- 시간: 모델 __call__만 perf_counter로 잰다(IQA·PNG 저장·인코딩 제외). step_ms(=enhance_ms) = 이 단계,
  cumulative_ms = 부모 cumulative_ms(측정값) + step_ms. 원본(열화 입력)은 0. 모델마다 클립당 첫 사용 전 워밍업 1회(측정 제외).
- 결측은 None(0으로 채우지 않음). 실패 방식 행은 만들지 않으며 10방식 모두 성공한 클립만 완료 checkpoint가 된다.
- summary.json은 실행이 모두 끝난 뒤(지표·영상·탐지 완료) 마지막에 쓴다. suite_version이 있는데 미완료면 API는 사용 불가.
"""
import argparse
import csv
import datetime
import hashlib
import html
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from . import detection_experiment as det
from .manifest import sha256_file

SUITE_VERSION = 'degradation-chains-v1'
DEGRADATION_VERSION = 1
BASE_SEED = 20261124
LOW_GAIN, LOW_GAMMA = 0.35, 2.2
BORDER = cv2.BORDER_REFLECT_101
LOWLIGHT_FORMULA = 'low = uint8(rint(255*0.35*(ref/255)**2.2)), float64 계산, rint=반올림(0.5는 짝수 쪽)'
SEED_RULE = 'np.random.default_rng(np.random.SeedSequence([base_seed, source_index, condition_index, source_frame_id]))'
CONDITIONS = [
    {'key': 'lowlight', 'label': '저조도(기준)', 'label_en': 'LOW-LIGHT', 'params': {},
     'operation': '추가 연산 없음(기준 저조도만)',
     'description': '깨끗한 참조에 감마 2.2·이득 0.35의 sRGB 공간 어둡게 만들기만 적용한 기준 조건'},
    {'key': 'gaussian_noise', 'label': '저조도 + 가우시안 노이즈', 'label_en': 'LOW-LIGHT + GAUSSIAN NOISE',
     'params': {'sigma_dn': 8.0, 'per_pixel_channel_independent': True},
     'operation': 'clip(rint(low + N(0, 8^2)), 0, 255), 픽셀·채널 독립, ' + SEED_RULE,
     'description': '기준 저조도에 표준편차 8 DN의 독립 가우시안 노이즈(0/255 clipping으로 어두운 곳 평균이 약간 올라감)'},
    {'key': 'motion_blur', 'label': '저조도 + 모션 블러', 'label_en': 'LOW-LIGHT + MOTION BLUR',
     'params': {'length_px': 15, 'direction': 'horizontal', 'kernel': '1x15 ones/15', 'border': 'REFLECT_101'},
     'operation': 'cv2.filter2D(low, -1, ones(1,15)/15, borderType=BORDER_REFLECT_101)',
     'description': '기준 저조도에 수평 15px 정규화 박스 커널(균일 이동 블러 근사)'},
    {'key': 'defocus', 'label': '저조도 + 초점 흐림', 'label_en': 'LOW-LIGHT + DEFOCUS',
     'params': {'kernel': [11, 11], 'sigma': 2.0, 'border': 'REFLECT_101'},
     'operation': 'cv2.GaussianBlur(low, (11,11), sigmaX=2, sigmaY=2, borderType=BORDER_REFLECT_101)',
     'description': '기준 저조도에 11×11 가우시안(σ=2) 흐림(실제 렌즈 PSF가 아닌 근사)'},
    {'key': 'low_resolution', 'label': '저조도 + 저해상도', 'label_en': 'LOW-LIGHT + LOW RESOLUTION',
     'params': {'factor': 4, 'downscale': 'INTER_AREA', 'upscale': 'INTER_CUBIC', 'evaluation_size': 'unchanged'},
     'operation': 'resize(low, 1/4, INTER_AREA) → resize(원래 크기, INTER_CUBIC)',
     'description': '가로·세로 1/4로 줄였다가 평가 크기로 되돌려 세부 정보를 잃게 함(평가 크기 640×360 유지)'},
    {'key': 'jpeg_compression', 'label': '저조도 + JPEG 압축', 'label_en': 'LOW-LIGHT + JPEG Q12',
     'params': {'quality': 12, 'codec': 'OpenCV JPEG encode/decode', 'storage': 'decoded array saved as lossless PNG'},
     'operation': 'cv2.imdecode(cv2.imencode(".jpg", low, [IMWRITE_JPEG_QUALITY, 12]))',
     'description': '정지영상 JPEG 품질 12로 인코딩·디코딩한 블록 압축 손상(낮은 비트레이트 동영상 코덱 재현 아님), 디코드 결과는 PNG로 무손실 저장'},
    {'key': 'color_cast', 'label': '저조도 + 색조 틀어짐', 'label_en': 'LOW-LIGHT + COLOR CAST',
     'params': {'bgr_gain': [0.65, 0.85, 1.25], 'clip': [0, 255]},
     'operation': 'clip(rint(low * [B 0.65, G 0.85, R 1.25]), 0, 255)',
     'description': '기준 저조도에 채널별 이득(B·G 감소, R 증가)을 곱한 색 편향(실제 광원 색온도 모사 아님)'},
]
COND_BY_KEY = {c['key']: c for c in CONDITIONS}
LIMITATIONS = [
    '모든 열화는 sRGB uint8 공간의 합성 연산이며 실제 센서·광학·ISP 물리 모델이 아닙니다(실측 저조도 촬영 주장 금지).',
    '깨끗한 참조는 H.264 주간 영상을 디코드·축소한 프레임이라 이미 압축 손실이 있으며 완전한 정답 영상이 아닙니다.',
    '가우시안 노이즈는 0/255에서 잘려(clipping) 어두운 영역 평균이 약간 올라가는 편향이 있습니다.',
    'JPEG 조건은 정지영상 JPEG 압축이며 낮은 비트레이트 동영상 코덱(H.264 등)을 재현하지 않습니다.',
    '소스 영상이 2개(주간 11·12, 각 2초 60프레임)뿐이라 일반화에 한계가 있습니다. 클립 평균은 표본이 작습니다.',
    '탐지(YOLO26n) 통계는 정답 박스가 없는 보조 출력이며, 깨끗한 참조의 탐지도 비교용일 뿐 정답이 아닙니다.',
]

# 방식 정의(순서 = 계산 순서, 부모가 항상 먼저). model None = 열화 입력 그대로.
METHOD_DEFS = {
    'original': {'parent': None, 'model': None, 'kind': 'input', 'label': '열화 입력', 'label_en': 'DEGRADED INPUT'},
    'zerodce_p1': {'parent': 'original', 'model': 'zerodce', 'kind': 'single', 'label': 'Zero-DCE++ 1차', 'label_en': 'ZERO-DCE++ PASS 1'},
    'zerodce_p2': {'parent': 'zerodce_p1', 'model': 'zerodce', 'kind': 'repeat', 'label': 'Zero-DCE++ 2차(1차 출력 재입력)', 'label_en': 'ZERO-DCE++ PASS 2'},
    'sci_p1': {'parent': 'original', 'model': 'sci', 'kind': 'single', 'label': 'SCI 1차', 'label_en': 'SCI PASS 1'},
    'sci_p2': {'parent': 'sci_p1', 'model': 'sci', 'kind': 'repeat', 'label': 'SCI 2차(1차 출력 재입력)', 'label_en': 'SCI PASS 2'},
    'ruas_p1': {'parent': 'original', 'model': 'ruas', 'kind': 'single', 'label': 'RUAS 1차', 'label_en': 'RUAS PASS 1'},
    'ruas_p2': {'parent': 'ruas_p1', 'model': 'ruas', 'kind': 'repeat', 'label': 'RUAS 2차(1차 출력 재입력)', 'label_en': 'RUAS PASS 2'},
    'realesrgan_aux': {'parent': 'original', 'model': 'realesrgan', 'kind': 'sr', 'label': 'Real-ESRGAN x4 (SR 보조, AREA 축소 평가)',
                       'label_en': 'REAL-ESRGAN x4 AUX (AREA-DOWNSCALED)'},
    'zerodce_sci': {'parent': 'zerodce_p1', 'model': 'sci', 'kind': 'cross', 'label': 'Zero-DCE++ → SCI (교차 체인)',
                    'label_en': 'ZERO-DCE++ -> SCI'},
    'sci_zerodce': {'parent': 'sci_p1', 'model': 'zerodce', 'kind': 'cross', 'label': 'SCI → Zero-DCE++ (교차 체인)',
                    'label_en': 'SCI -> ZERO-DCE++'},
}
METHODS = list(METHOD_DEFS)
PARENT_METHODS = {d['parent'] for d in METHOD_DEFS.values() if d['parent']}
MODEL_NAMES = ['zerodce', 'sci', 'ruas', 'realesrgan']
COMPARISONS = {'compare_zerodce.mp4': ['original', 'zerodce_p1', 'zerodce_p2'], 'compare_sci.mp4': ['original', 'sci_p1', 'sci_p2'],
               'compare_ruas.mp4': ['original', 'ruas_p1', 'ruas_p2'], 'compare_realesrgan_aux.mp4': ['original', 'realesrgan_aux'],
               'compare_zerodce_sci.mp4': ['original', 'zerodce_p1', 'zerodce_sci'],
               'compare_sci_zerodce.mp4': ['original', 'sci_p1', 'sci_zerodce']}
REFERENCE = det.REFERENCE
SR_SCALE = 4
SETTINGS = {'device': 'cpu', 'precision': 'float32', 'torch_threads': 2, 'warmup': 1, 'passes': 2, 'sr_scale': SR_SCALE,
            'sr_evaluation_downscale': 'INTER_AREA', 'warmup_policy': '모델별 클립당 1회(첫 사용 입력의 복사본, 측정·기록 제외)'}
NR = ['niqe', 'brisque']
FR = ['psnr', 'ssim', 'lpips']
QUALITY = NR + FR
DIAGNOSTICS = ['mean_luma', 'saturation_fraction', 'dark_fraction']
TIMING = ['enhance_ms', 'cumulative_ms']
SUMMARY_METRICS = QUALITY + DIAGNOSTICS + TIMING
HIGHER_BETTER = {'niqe': False, 'brisque': False, 'psnr': True, 'ssim': True, 'lpips': False}
SAT_LEVEL, DARK_LEVEL = 250, 5
FRAME_FIELDS = ['clip_id', 'source_clip_id', 'condition', 'method', 'frame_id', 'source_frame_id', 'timestamp', 'parent_method',
                'chain', 'input_sha256', 'parent_output_sha256', 'output_sha256', 'enhance_ms', 'step_ms', 'cumulative_ms',
                'timing_source', 'niqe', 'brisque', 'psnr', 'ssim', 'lpips', 'psnr_exact_match', 'mean_luma',
                'saturation_fraction', 'dark_fraction', 'output_png', 'native_png', 'native_shape', 'native_output_sha256', 'errors']
SUMMARY_FIELDS = ['clip_id', 'source_clip_id', 'condition', 'method', 'status', 'reason', 'parent_method', 'metric', 'mean', 'std',
                  'valid', 'total', 'delta_original', 'delta_original_n', 'delta_previous', 'delta_previous_n',
                  'exact_matches', 'identical_to_parent']
GROUP_FIELDS = ['condition', 'method', 'metric', 'macro_mean', 'n_clips_valid', 'n_clips_total',
                'macro_delta_original', 'n_clips_delta_original']
AGGREGATE_FILES = ['summary.json', 'summary.csv', 'frames.jsonl', 'frames.csv', 'inputs_manifest.json', 'run_metadata.json',
                   'common_frame_summary.json', 'common_frame_summary.csv', 'group_summary.json', 'group_summary.csv', 'report.html']
MARKER = 'DEGRADATION_SUITE.json'
CODE_FILES = ['nightdemo/degradation_experiment.py', 'scripts/build_degradation_experiment.py', 'nightdemo/models.py',
              'nightdemo/metrics.py', 'nightdemo/ruas.py', 'nightdemo/detection_experiment.py']
ROOT = Path(__file__).resolve().parents[1]
SMOKE_FRAMES = 2


class ClipError(RuntimeError):
    """클립 전체를 계산할 수 없는 오류(입력 해시·체인 해시 불일치 등)."""


# ---------- 공통 유틸 ----------

def _err(e):
    return f'{type(e).__name__}: {e}'


def frame_name(i):
    return f'f{i:06d}.png'


def finite(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


array_sha256 = det.array_sha256
canonical_sha256 = det.canonical_sha256


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec='seconds')


def stamp():
    return f'{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}-{uuid.uuid4().hex[:6]}'


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_records(path, records):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)


def read_records(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def write_csv(path, rows, fields):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: ('' if r.get(k) is None else
                            json.dumps(r[k], ensure_ascii=False) if isinstance(r.get(k), (dict, list)) else
                            repr(r[k]) if isinstance(r.get(k), float) else r[k]) for k in fields})
    os.replace(tmp, path)


def chain_of(method):
    """['zerodce', 'sci'] 처럼 원본에서 이 방식까지 거친 모델 순서."""
    out = []
    while method and METHOD_DEFS[method]['model']:
        out.append(METHOD_DEFS[method]['model'])
        method = METHOD_DEFS[method]['parent']
    return out[::-1]


# ---------- 이미지 I/O ----------

def validate_output(out, shape=None, what='모델'):
    if not isinstance(out, np.ndarray) or out.dtype != np.uint8 or out.ndim != 3 or out.shape[2] != 3:
        raise RuntimeError(f'{what} 출력이 HxWx3 uint8 배열이 아닙니다: {type(out).__name__} '
                           f'{getattr(out, "dtype", None)} {getattr(out, "shape", None)}')
    if shape is not None and tuple(out.shape) != tuple(shape):
        raise RuntimeError(f'{what} 출력 크기 {out.shape}가 기대값 {tuple(shape)}과 다릅니다')
    return out


def read_png(path, expect_hw=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'PNG 없음: {path}')
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f'3채널 8bit PNG가 아닙니다: {path}')
    if expect_hw is not None and tuple(img.shape[:2]) != tuple(expect_hw):
        raise ValueError(f'PNG 크기 {img.shape[1]}x{img.shape[0]}가 기대값과 다릅니다: {path}')
    return img


def write_png(path, img):
    """무손실 PNG 저장(디코드 왕복 일치 확인). 기존 파일이 있으면 실패(덮어쓰기 금지)."""
    path = Path(path)
    validate_output(img, what='PNG 저장 대상')
    ok, buf = cv2.imencode('.png', img)
    if not ok:
        raise RuntimeError(f'PNG 인코딩 실패: {path}')
    back = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if back is None or not np.array_equal(back, img):
        raise RuntimeError(f'PNG 무손실 왕복 검사 실패: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'xb') as f:
        f.write(buf.tobytes())
    return hashlib.sha256(buf.tobytes()).hexdigest()


# ---------- 열화 ----------

def lowlight(ref):
    x = ref.astype(np.float64) / 255.0
    return np.clip(np.rint(255.0 * LOW_GAIN * np.power(x, LOW_GAMMA)), 0, 255).astype(np.uint8)


def frame_rng(source_index, condition_index, source_frame_id):
    return np.random.default_rng(np.random.SeedSequence([BASE_SEED, int(source_index), int(condition_index), int(source_frame_id)]))


def degrade(condition, ref, *, source_index, source_frame_id):
    """깨끗한 참조 BGR uint8 → (열화 BGR uint8, 프레임 정보). ref는 바꾸지 않는다."""
    validate_output(ref, what='참조')
    if condition not in COND_BY_KEY:
        raise ValueError(f'알 수 없는 열화 조건: {condition}')
    c, ci = COND_BY_KEY[condition], [x['key'] for x in CONDITIONS].index(condition)
    p, low, info = c['params'], lowlight(ref), {}
    h, w = low.shape[:2]
    if condition == 'lowlight':
        out = low
    elif condition == 'gaussian_noise':
        noise = frame_rng(source_index, ci, source_frame_id).normal(0.0, p['sigma_dn'], low.shape)
        out = np.clip(np.rint(low.astype(np.float64) + noise), 0, 255).astype(np.uint8)
        info['seed_entropy'] = [BASE_SEED, int(source_index), ci, int(source_frame_id)]
    elif condition == 'motion_blur':
        k = np.full((1, p['length_px']), 1.0 / p['length_px'], np.float32)
        out = cv2.filter2D(low, -1, k, borderType=BORDER)
    elif condition == 'defocus':
        out = cv2.GaussianBlur(low, tuple(p['kernel']), sigmaX=p['sigma'], sigmaY=p['sigma'], borderType=BORDER)
    elif condition == 'low_resolution':
        small = cv2.resize(low, (max(1, w // p['factor']), max(1, h // p['factor'])), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        info['small_size'] = [small.shape[1], small.shape[0]]
    elif condition == 'jpeg_compression':
        ok, buf = cv2.imencode('.jpg', low, [cv2.IMWRITE_JPEG_QUALITY, p['quality']])
        if not ok:
            raise RuntimeError('JPEG 인코딩 실패')
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        info['jpeg_bytes'] = int(buf.size)
        info['jpeg_identical_to_lowlight'] = bool(np.array_equal(out, low))
    else:   # color_cast
        out = np.clip(np.rint(low.astype(np.float64) * np.array(p['bgr_gain'], np.float64)), 0, 255).astype(np.uint8)
    out = np.ascontiguousarray(out, dtype=np.uint8)
    validate_output(out, ref.shape, what=f'열화({condition})')
    return out, info


# ---------- 지표 ----------

def image_stats(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return {'mean_luma': float(gray.mean()), 'saturation_fraction': float((img.max(axis=2) >= SAT_LEVEL).mean()),
            'dark_fraction': float((gray <= DARK_LEVEL).mean())}


def evaluate_frame(img, ref, iqa, lpips):
    """NIQE/BRISQUE + 깨끗한 참조 대비 PSNR/SSIM/LPIPS + 밝기 진단. 계산 불가 값은 None과 errors 사유."""
    from . import metrics as nd_metrics
    rec, errors = {}, {}
    out, errs = iqa.score(img)
    for name in NR:
        v = finite(out.get(name))
        rec[name] = v
        if v is None:
            status = (getattr(iqa, 'status', {}) or {}).get(name) or {}
            errors[name] = errs.get(name) or status.get('reason') or f'{name} 값 없음(사유 미상)'
    rec.update(psnr=None, ssim=None, lpips=None, psnr_exact_match=None)
    if img.shape != ref.shape:
        raise ValueError(f'참조 크기 {ref.shape}와 평가 이미지 {img.shape}가 다릅니다')
    try:
        p = nd_metrics.psnr(img, ref)
        if p == math.inf:
            rec['psnr_exact_match'] = True
            errors['psnr'] = 'PSNR=∞: 참조와 완전 일치(MSE=0), 평균에서 제외, psnr_exact_match=true'
        elif finite(p) is not None:
            rec['psnr'], rec['psnr_exact_match'] = float(p), False
        else:
            errors['psnr'] = f'PSNR 비유한값: {p}'
    except Exception as e:
        errors['psnr'] = f'PSNR 계산 실패: {_err(e)}'
    try:
        s = nd_metrics.ssim(img, ref)
        if finite(s) is not None:
            rec['ssim'] = float(s)
        else:
            errors['ssim'] = f'SSIM 비유한값: {s}'
    except Exception as e:
        errors['ssim'] = f'SSIM 계산 실패: {_err(e)}'
    if lpips is None or not getattr(lpips, 'available', False):
        errors['lpips'] = getattr(lpips, 'reason', None) or 'LPIPS 사용 불가'
    else:
        try:
            v = finite(lpips(img, ref))
            rec['lpips'] = v
            if v is None:
                errors['lpips'] = 'LPIPS 비유한값'
        except Exception as e:
            errors['lpips'] = f'LPIPS 계산 실패: {_err(e)}'
    rec.update(image_stats(img))
    rec['errors'] = errors
    return rec


# ---------- 실행 컨텍스트(실제 모델) ----------

class Context:
    """실제 모델/IQA를 처음 요청될 때 한 번 로드한다(CPU, float32, torch 2스레드). 테스트는 같은 인터페이스의 가짜를 넘긴다."""

    def __init__(self, assets):
        self.assets, self.models, self.model_info = assets, {}, {}
        self._torch, self._iqa, self._lpips = None, None, None

    def torch(self):
        if self._torch is None:
            import torch
            self._torch = torch
        self._torch.set_num_threads(SETTINGS['torch_threads'])
        return self._torch

    def ensure_threads(self):
        if self._torch is not None:
            self._torch.set_num_threads(SETTINGS['torch_threads'])

    def iqa(self):
        if self._iqa is None:
            self.torch()
            from .metrics import IqaMetrics
            self._iqa = IqaMetrics(self.assets.get('iqa'))
        return self._iqa

    def lpips(self):
        if self._lpips is None:
            self.torch()
            from .metrics import LpipsMetric
            self._lpips = LpipsMetric(self.assets.get('lpips'))
        return self._lpips

    def describe_metrics(self):
        return {'iqa': self._iqa.describe() if self._iqa is not None else None,
                'lpips': None if self._lpips is None else {'available': self._lpips.available, 'reason': self._lpips.reason}}

    def enhancer(self, name):
        if name in self.models:
            return self.models[name]
        sec = self.assets.get(name) or {}
        info = {'status': 'failed', 'error': None, 'device': 'cpu', 'precision': None,
                'torch_threads': SETTINGS['torch_threads'],
                'weights_path': str(sec['weights']) if sec.get('weights') else None,
                'weights_sha256': sha256_file(sec['weights']) if sec.get('weights') and Path(sec['weights']).is_file() else None}
        enh = None
        try:
            torch = self.torch()
            from . import models
            if name == 'ruas':
                from .ruas import load_ruas
                enh = load_ruas(sec, torch)
                info.update(enh.info)
            elif name == 'zerodce':
                enh = models._build_zerodce(torch, sec)
            elif name == 'sci':
                enh = models._build_sci(torch, sec)
                info['weights_label'] = Path(sec['weights']).stem
            elif name == 'realesrgan':
                enh = models._build_realesrgan(torch, sec)
                info['native_scale'] = SR_SCALE
            else:
                raise ValueError(f'알 수 없는 모델: {name}')
            if getattr(enh, 'blend', 1.0) != 1.0:
                raise RuntimeError(f'{name} 출력 혼합이 100%가 아닙니다')
            net = getattr(enh, 'net', None)
            if net is not None:
                param = next(net.parameters())
                info['precision'], info['device'] = str(param.dtype).replace('torch.', ''), str(param.device)
                if info['precision'] != 'float32' or info['device'] != 'cpu':
                    raise RuntimeError(f'{name} 장치/정밀도가 cpu/float32가 아닙니다: {info["device"]}/{info["precision"]}')
            info['torch_threads'] = torch.get_num_threads()
            info['status'] = 'ok'
        except Exception as e:
            enh, info['error'] = None, _err(e)
        self.models[name], self.model_info[name] = enh, info
        return enh


# ---------- identity ----------

def assets_fingerprint(assets):
    def h(p):
        return sha256_file(p) if p and Path(p).is_file() else None
    out = {name: {k: h((assets.get(name) or {}).get(k)) for k in ('source', 'weights')} for name in MODEL_NAMES}
    ruas = assets.get('ruas') or {}
    repo = Path(ruas.get('repo_dir') or Path(ruas.get('source') or '.').parent)
    out['ruas'].update(variant=ruas.get('checkpoint_variant'), operations=h(repo / 'operations.py'), genotypes=h(repo / 'genotypes.py'))
    for name in NR:
        out[name] = h(((assets.get('iqa') or {}).get(name) or {}).get('weights'))
    lp = assets.get('lpips') or {}
    out['lpips'] = {k: h(lp.get(k)) for k in ('backbone_weights', 'linear_weights')}
    return out


def code_hashes():
    return {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in CODE_FILES}


def package_versions():
    out = {}
    for name in ('torch', 'torchvision', 'numpy', 'opencv-python', 'opencv-python-headless', 'pyiqa', 'ultralytics'):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    out['cv2'] = cv2.__version__
    out['numpy_runtime'] = np.__version__
    return out


def ffmpeg_version():
    exe = shutil.which('ffmpeg')
    if not exe:
        return {'path': None, 'version': None}
    try:
        r = subprocess.run([exe, '-hide_banner', '-version'], capture_output=True, text=True, timeout=20)
        return {'path': exe, 'version': (r.stdout.splitlines() or [''])[0]}
    except Exception as e:
        return {'path': exe, 'version': None, 'error': _err(e)}


def environment_info():
    return {'python': sys.version, 'platform': platform.platform(), 'machine': platform.machine(), 'cpu_count': os.cpu_count(),
            'device': 'cpu', 'packages': package_versions(), 'ffmpeg': ffmpeg_version()}


def clip_identity(spec, assets_fp, code, env):
    """재사용 판단용 identity: 참조 파일 해시·조건·코드·설정·가중치·영상 인코더/레이아웃·환경(패키지/파이썬/ffmpeg)."""
    keep = ('id', 'source_clip_id', 'source_index', 'condition', 'condition_index', 'frame_count', 'source_frame_ids',
            'timestamps', 'width', 'height', 'fps', 'reference_png_sha256', 'degradation')
    return {'suite_version': SUITE_VERSION, 'clip': {k: spec[k] for k in keep}, 'methods': METHOD_DEFS,
            'comparisons': COMPARISONS, 'settings': SETTINGS, 'assets': assets_fp, 'code': code,
            'encoder': det.ENCODER, 'layout_version': det.LAYOUT_VERSION,
            'environment': {'python': env['python'], 'packages': env['packages'], 'ffmpeg': env['ffmpeg'].get('version')}}


# ---------- 입력(소스 manifest·참조) ----------

def load_sources(source_root):
    """기존 실험 root → 깨끗한 참조가 있는 synthetic 클립 목록(manifest 순서)."""
    path = Path(source_root) / 'results' / 'inputs_manifest.json'
    data = read_json(path)
    sources = [c for c in data.get('clips') or [] if isinstance(c, dict) and c.get('reference_type') == 'synthetic'
               and c.get('reference_dir')]
    if not sources:
        raise SystemExit(f'{path}: 깨끗한 참조(reference_dir)가 있는 synthetic 클립이 없습니다')
    for c in sources:
        n = c.get('frame_count')
        if (not isinstance(n, int) or len(c.get('reference_png_sha256') or []) != n or len(c.get('source_frame_ids') or []) != n
                or len(c.get('timestamps') or []) != n):
            raise SystemExit(f'{c.get("id")}: reference_png_sha256/source_frame_ids/timestamps 길이가 frame_count와 다릅니다')
    return sources, sha256_file(path)


def source_label(src):
    import re
    m = re.search(r'day(\d+)', src['id'], re.IGNORECASE)
    return f'주간 {m.group(1)}' if m else src['id']


def build_specs(sources, frames=None):
    specs = []
    for si, src in enumerate(sources):
        n = src['frame_count'] if frames is None else frames
        if not 1 <= n <= src['frame_count']:
            raise SystemExit(f'--frames는 1~{src["frame_count"]}이어야 합니다: {n}')
        for ci, cond in enumerate(CONDITIONS):
            cid = f'{src["id"]}-{cond["key"]}'
            degradation = {'version': DEGRADATION_VERSION, 'condition': cond['key'], 'label': cond['label'], 'label_en': cond['label_en'],
                           'description': cond['description'], 'params': cond['params'], 'operation': cond['operation'],
                           'order': '깨끗한 참조 → 기준 저조도(lowlight) → 조건 연산', 'lowlight_formula': LOWLIGHT_FORMULA,
                           'lowlight': {'gain': LOW_GAIN, 'gamma': LOW_GAMMA}, 'base_seed': BASE_SEED, 'seed_rule': SEED_RULE,
                           'border': 'BORDER_REFLECT_101', 'synthetic': True, 'physical_sensor_model': False}
            specs.append({
                'id': cid, 'title': f'{source_label(src)} · {cond["label"]} (합성 화질 열화)', 'reference_type': 'synthetic',
                'source_clip_id': src['id'], 'source_index': si, 'condition': cond['key'], 'condition_index': ci,
                'fps': float(src['fps']), 'width': int(src['width']), 'height': int(src['height']), 'frame_count': n,
                'start_frame': src.get('start_frame', 0), 'end_frame_exclusive': src.get('start_frame', 0) + n,
                'start_sec': src.get('start_sec', 0), 'end_sec': float(src['timestamps'][n - 1]) + 1.0 / float(src['fps']),
                'source': src.get('source'), 'license': src.get('license'), 'source_path': src.get('source_path'),
                'source_sha256': src.get('source_sha256'), 'source_reference_dir': src['reference_dir'],
                'source_frame_ids': list(src['source_frame_ids'][:n]), 'timestamps': list(src['timestamps'][:n]),
                'reference_png_sha256': list(src['reference_png_sha256'][:n]), 'degradation': degradation,
                'alignment': {'verified': True, 'reason': '같은 참조 배열에서 열화를 만들고 공간·시간 변환 없음(저해상도는 평가 크기로 복원)'},
                'reference_note': 'H.264 주간 영상 디코드·640×360 축소 프레임 = 열화 합성 전 깨끗한 참조 원본(무손실 원본 아님)'})
    return specs


def prepare_reference(src, res):
    """참조 PNG를 source당 1회 새 root(results/references/<id>/)로 복사·검증. 이미 있으면 해시만 확인(덮어쓰기 없음)."""
    dst = res / 'references' / src['id']
    dst.mkdir(parents=True, exist_ok=True)
    hw = (src['height'], src['width'])
    arrays, array_shas = [], []
    for i, want in enumerate(src['reference_png_sha256']):
        s, d = Path(src['reference_dir']) / frame_name(i), dst / frame_name(i)
        if sha256_file(s) != want:
            raise ClipError(f'{src["id"]} 참조 {s.name}: 소스 manifest 해시와 다름')
        if d.exists():
            if sha256_file(d) != want:
                raise ClipError(f'{d}: 이미 있는 참조 복사본의 해시가 다릅니다(덮어쓰지 않음)')
        else:
            tmp = d.with_name(d.name + '.tmp')
            shutil.copyfile(s, tmp)
            if sha256_file(tmp) != want:
                tmp.unlink(missing_ok=True)
                raise ClipError(f'{d}: 참조 복사 후 해시 불일치')
            os.replace(tmp, d)
        img = read_png(d, hw)
        arrays.append(img)
        array_shas.append(array_sha256(img))
    return {'dir': dst, 'arrays': arrays, 'array_sha256': array_shas}


# ---------- 클립 계산 ----------

def make_record(spec, method, i, in_sha, parent_out_sha, out_sha, step_ms, cumulative_ms, metrics_rec, rel_png, timing_source):
    d = METHOD_DEFS[method]
    rec = {'clip_id': spec['id'], 'source_clip_id': spec['source_clip_id'], 'condition': spec['condition'], 'method': method,
           'frame_id': i, 'source_frame_id': spec['source_frame_ids'][i], 'timestamp': spec['timestamps'][i],
           'parent_method': d['parent'], 'chain': chain_of(method), 'input_sha256': in_sha, 'parent_output_sha256': parent_out_sha,
           'output_sha256': out_sha, 'enhance_ms': step_ms, 'step_ms': step_ms, 'cumulative_ms': cumulative_ms,
           'timing_source': timing_source, 'output_png': rel_png, 'native_png': None, 'native_shape': None,
           'native_output_sha256': None}
    rec.update({k: v for k, v in metrics_rec.items() if k != 'errors'})
    rec['errors'] = dict(metrics_rec.get('errors') or {})
    return rec


def run_method(ctx, spec, method, enh, inputs, parent_rows, refs, work, warmed, clock):
    """한 방식의 모든 프레임. 입력은 부모 메모리 출력 그대로. (레코드, 평가 크기 출력 배열) 반환, 문제는 예외."""
    d, cid = METHOD_DEFS[method], spec['id']
    h, w = spec['height'], spec['width']
    sr = d['model'] == 'realesrgan'
    shape = (h * SR_SCALE, w * SR_SCALE, 3) if sr else (h, w, 3)
    iqa, lpips = ctx.iqa(), ctx.lpips()
    if d['model'] not in warmed:
        validate_output(enh(inputs[0].copy()), shape, what=f'{d["model"]} warmup')
        warmed.add(d['model'])
    if hasattr(ctx, 'ensure_threads'):
        ctx.ensure_threads()
    records, outs = [], []
    for i, inp in enumerate(inputs):
        in_sha = array_sha256(inp)
        parent_sha = parent_rows[i]['output_sha256']
        if in_sha != parent_sha:
            raise ClipError(f'{cid}/{method}/frame {i}: 입력 해시가 부모 {d["parent"]} 출력 해시와 다름')
        t0 = clock()
        out = enh(inp)
        ms = (clock() - t0) * 1000.0
        if array_sha256(inp) != in_sha:
            raise ClipError(f'{cid}/{method}/frame {i}: 모델이 입력 배열을 변경했습니다')
        if not math.isfinite(ms) or ms < 0:
            raise RuntimeError(f'시간 측정 오류 {ms}')
        validate_output(out, shape, what=method)
        native_rel = native_sha = None
        if sr:
            native_rel = f'{cid}/{method}/native/{frame_name(i)}'
            write_png(work / method / 'native' / frame_name(i), out)
            native_sha = array_sha256(out)
            ev = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)
        else:
            ev = out
        ev = np.ascontiguousarray(ev)
        write_png(work / method / frame_name(i), ev)
        m = evaluate_frame(ev, refs[i], iqa, lpips)
        parent_cum = parent_rows[i]['cumulative_ms']
        rec = make_record(spec, method, i, in_sha, parent_sha, array_sha256(ev), ms, parent_cum + ms, m,
                          f'{cid}/{method}/{frame_name(i)}', 'measured')
        if sr:
            rec.update(native_png=native_rel, native_shape=list(out.shape), native_output_sha256=native_sha)
        records.append(rec)
        outs.append(ev)
    return records, outs


def compute_clip(ctx, spec, ref, work, log, clock):
    """열화 입력 생성·평가 → METHOD_DEFS 순서로 체인 계산. (records, method_status, degradation_frames, input_file_sha256)."""
    n, cid = spec['frame_count'], spec['id']
    refs = ref['arrays'][:n]
    iqa, lpips = ctx.iqa(), ctx.lpips()
    degraded, deg_frames, input_files, rows = [], [], [], {}
    records, status, outputs = [], {}, {}
    for i in range(n):
        r_sha = array_sha256(refs[i])
        if r_sha != ref['array_sha256'][i]:
            raise ClipError(f'{cid}: 참조 배열이 바뀌었습니다(frame {i})')
        img, info = degrade(spec['condition'], refs[i], source_index=spec['source_index'], source_frame_id=spec['source_frame_ids'][i])
        if array_sha256(refs[i]) != r_sha:
            raise ClipError(f'{cid}: 열화 중 참조 배열이 바뀌었습니다(frame {i})')
        sha = array_sha256(img)
        input_files.append(write_png(work / 'original' / frame_name(i), img))
        m = evaluate_frame(img, refs[i], iqa, lpips)
        rec = make_record(spec, 'original', i, sha, None, sha, 0.0, 0.0, m, f'{cid}/original/{frame_name(i)}', 'none(degraded input)')
        records.append(rec)
        degraded.append(img)
        deg_frames.append({'frame_id': i, 'source_frame_id': spec['source_frame_ids'][i], 'reference_array_sha256': r_sha,
                           'degraded_array_sha256': sha, **info})
    outputs['original'], rows['original'] = degraded, records[:]
    status['original'] = {'status': 'ok'}
    warmed = set()
    for method, d in METHOD_DEFS.items():
        if method == 'original':
            continue
        parent = d['parent']
        if status.get(parent, {}).get('status') != 'ok':
            status[method] = {'status': 'failed', 'error': f'부모 {parent} 실패로 계산하지 않음'}
            continue
        try:
            enh = ctx.enhancer(d['model'])
            if enh is None:
                raise RuntimeError(f'{d["model"]} 로드 실패: {(ctx.model_info.get(d["model"]) or {}).get("error")}')
            recs, outs = run_method(ctx, spec, method, enh, outputs[parent], rows[parent], refs, work, warmed, clock)
        except Exception as e:
            log(f'  ! {cid}/{method} 실패: {_err(e)}')
            status[method] = {'status': 'failed', 'error': _err(e)}
            shutil.rmtree(work / method, ignore_errors=True)
            continue
        records += recs
        status[method] = {'status': 'ok'}
        rows[method] = recs
        if method in PARENT_METHODS:
            outputs[method] = outs
        log(f'  {cid} {method} 완료({n}프레임)')
    return records, status, deg_frames, input_files


def verify_chain(records):
    index = {(r['clip_id'], r['method'], r['frame_id']): r for r in records}
    problems = []
    for r in records:
        parent = r.get('parent_method')
        if parent is None:
            if r['input_sha256'] != r['output_sha256']:
                problems.append(f'{r["clip_id"]}/{r["method"]}/{r["frame_id"]}: 원본 입력/출력 해시 다름')
            continue
        p = index.get((r['clip_id'], parent, r['frame_id']))
        if p is None:
            problems.append(f'{r["clip_id"]}/{r["method"]}/{r["frame_id"]}: 부모 {parent} 레코드 없음')
        elif p['output_sha256'] != r['input_sha256']:
            problems.append(f'{r["clip_id"]}/{r["method"]}/{r["frame_id"]}: 입력 해시가 부모 {parent} 출력 해시와 다름')
        elif abs((p['cumulative_ms'] + r['step_ms']) - r['cumulative_ms']) > 1e-6:
            problems.append(f'{r["clip_id"]}/{r["method"]}/{r["frame_id"]}: cumulative_ms ≠ 부모 누적 + step_ms')
    return problems


def chain_digests(records):
    groups = {}
    for r in sorted(records, key=lambda r: (r['method'], r['frame_id'])):
        groups.setdefault(r['method'], hashlib.sha256()).update(
            f'{r["frame_id"]}:{r["input_sha256"]}:{r["output_sha256"]}:{r.get("parent_method")}\n'.encode())
    return {m: h.hexdigest() for m, h in groups.items()}


# ---------- 영상/모자이크(지표 계산 후 저장된 PNG에서) ----------

def draw_label(img, text, sub=None, color=(255, 255, 255)):
    out = img.copy()
    w = out.shape[1]
    cv2.rectangle(out, (0, 0), (w, 26), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    if sub:
        h = out.shape[0]
        cv2.rectangle(out, (0, h - 20), (w, h), (0, 0, 0), -1)
        cv2.putText(out, sub, (6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
    return out


def tile(panels, cols):
    h, w = panels[0].shape[:2]
    rows = []
    for i in range(0, len(panels), cols):
        row = list(panels[i:i + cols]) + [np.zeros((h, w, 3), np.uint8)] * (cols - len(panels[i:i + cols]))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def panel_label(method, spec):
    if method == REFERENCE:
        return 'CLEAN REF (BEFORE SYNTHETIC DEGRADATION)'
    if method == 'original':
        return f'DEGRADED INPUT: {spec["degradation"]["label_en"]}'
    return METHOD_DEFS[method]['label_en']


def _frame_dir(work, ref_dir, method):
    return ref_dir if method == REFERENCE else work / method


def render_clip_videos(spec, work, ref_dir, status, writer_factory, log):
    """display.mp4(방식별, 라벨 없음)·compare_*.mp4(라벨)·mosaic_mid.png. 반환 {상대경로: 정보}, 실패는 예외."""
    cid, n, w, h, fps = spec['id'], spec['frame_count'], spec['width'], spec['height'], spec['fps']
    ok = [m for m in METHODS if (status.get(m) or {}).get('status') == 'ok']
    hw, videos = (h, w), {}

    def encode(path, width, height, frames):
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = writer_factory(path, width, height, fps)
        count = 0
        try:
            for f in frames:
                writer.write(f)
                count += 1
            writer.close()
        except BaseException:
            writer.abort()
            raise
        return {'frames': count, 'fps': fps, 'width': width, 'height': height, 'codec': det.ENCODER['codec'],
                'pix_fmt': det.ENCODER['pix_fmt'], 'crf': det.ENCODER['crf']}

    for m in ok + [REFERENCE]:
        d = _frame_dir(work, ref_dir, m)
        info = encode(work / m / 'display.mp4' if m != REFERENCE else work / REFERENCE / 'display.mp4', w, h,
                      (read_png(d / frame_name(i), hw) for i in range(n)))
        videos[f'{cid}/{m}/display.mp4'] = info
    for name, methods in COMPARISONS.items():
        if not all(m in ok for m in methods):
            continue
        ms = methods + [REFERENCE]
        rows, cols = det.grid_shape(len(ms))

        def frames(ms=ms, cols=cols):
            for i in range(n):
                sub = f'frame {i}  src {spec["source_frame_ids"][i]}  t={spec["timestamps"][i]:.3f}s'
                panels = [draw_label(read_png(_frame_dir(work, ref_dir, m) / frame_name(i), hw), panel_label(m, spec), sub,
                                     (0, 255, 255) if m in (REFERENCE, 'original') else (255, 255, 255)) for m in ms]
                yield tile(panels, cols)
        videos[f'{cid}/{name}'] = {**encode(work / name, cols * w, rows * h, frames()), 'methods': ms}
        log(f'  {cid} 영상 {name}')
    mid = n // 2
    ms = ok + [REFERENCE]
    panels = [draw_label(read_png(_frame_dir(work, ref_dir, m) / frame_name(mid), hw), panel_label(m, spec),
                         f'frame {mid}  t={spec["timestamps"][mid]:.3f}s', (0, 255, 255) if m in (REFERENCE, 'original') else (255, 255, 255))
              for m in ms]
    write_png(work / 'mosaic_mid.png', tile(panels, 4))
    videos[f'{cid}/mosaic_mid.png'] = {'frame_id': mid, 'methods': ms}
    return videos


# ---------- 클립 처리(checkpoint) ----------

def required_outputs(records, videos):
    """클립 폴더 기준 필수 출력 상대경로: frames.jsonl·방식별 PNG·SR native PNG·MP4·mosaic(clip_meta.json 자신 제외)."""
    rels = {'frames.jsonl'}
    for r in records:
        rels.update(p.split('/', 1)[1] for p in (r.get('output_png'), r.get('native_png')) if p)
    rels.update(k.split('/', 1)[1] for k in videos or {})
    return sorted(rels)


def file_hash_map(clip_dir, rels):
    return {rel: sha256_file(clip_dir / rel) for rel in rels}


def reusable(meta, clip_dir, ident_sha, n):
    """완료·identity 일치 + file_sha256 맵의 모든 필수 출력이 존재하고 바이트 해시가 같을 때만 재사용."""
    if not meta or meta.get('status') != 'complete' or meta.get('identity_sha256') != ident_sha:
        return False
    if any((meta.get('method_status') or {}).get(m, {}).get('status') != 'ok' for m in METHODS):
        return False
    hashes, videos = meta.get('file_sha256'), meta.get('videos')
    if not isinstance(hashes, dict) or not hashes or not videos:
        return False
    try:
        for rel, want in hashes.items():
            p = Path(rel)
            if p.is_absolute() or '..' in p.parts or rel == 'clip_meta.json':
                return False
            if not (clip_dir / p).is_file() or sha256_file(clip_dir / p) != want:
                return False
        records = read_records(clip_dir / 'frames.jsonl')
    except (OSError, ValueError):
        return False
    if len(records) != n * len(METHODS):
        return False
    return set(required_outputs(records, videos)) <= set(hashes)


def process_clip(ctx, spec, ref, res, ident, writer_factory, log, clock):
    """완료 checkpoint가 같은 identity면 재사용, 아니면 임시 폴더에서 계산 후 results/<id>로 승격.

    10방식 모두 성공해야 complete. 실패 클립은 results/<id>.bak-failed-*에 보존하고 ClipError를 던진다.
    """
    cid, n = spec['id'], spec['frame_count']
    ident_sha = canonical_sha256(ident)
    final = res / cid
    meta_path = final / 'clip_meta.json'
    old = None
    if meta_path.is_file():
        try:
            old = read_json(meta_path)
        except (OSError, ValueError):
            old = None
    if reusable(old, final, ident_sha, n):
        log(f'{cid}: identity 동일 완료 checkpoint 재사용')
        return old, read_records(final / 'frames.jsonl')
    work = res / f'.work-{cid}-{uuid.uuid4().hex[:8]}'
    work.mkdir()
    log(f'{cid}: 계산 시작({n}프레임)')
    try:
        records, status, deg_frames, input_files = compute_clip(ctx, spec, ref, work, log, clock)
        problems = verify_chain(records)
        meta = {'clip_id': cid, 'status': 'failed', 'identity_sha256': ident_sha, 'identity': ident,
                'method_status': status, 'model_info': dict(getattr(ctx, 'model_info', {}) or {}), 'chain_problems': problems,
                'chain_digests': chain_digests(records), 'degradation_frames': deg_frames, 'input_png_sha256': input_files,
                'videos': {}, 'video_errors': []}
        failed = [m for m in METHODS if status.get(m, {}).get('status') != 'ok']
        if not failed and not problems:
            try:
                meta['videos'] = render_clip_videos(spec, work, ref['dir'], status, writer_factory, log)
            except Exception as e:
                meta['video_errors'].append(_err(e))
        write_records(work / 'frames.jsonl', records)
        if not failed and not problems and not meta['video_errors']:
            meta['file_sha256'] = file_hash_map(work, required_outputs(records, meta['videos']))
            meta['status'], meta['completed_at'] = 'complete', now_iso()
        write_json(work / 'clip_meta.json', meta)
    except BaseException as e:
        try:
            (work / 'error.txt').write_text(_err(e), encoding='utf-8')
            os.rename(work, res / f'{cid}.bak-failed-{stamp()}')
        except OSError:
            pass
        raise
    if meta['status'] != 'complete':
        dest = res / f'{cid}.bak-failed-{stamp()}'
        os.rename(work, dest)
        reasons = [f'{m}: {status[m].get("error")}' for m in failed] + problems + meta['video_errors']
        raise ClipError(f'{cid} 미완료(보존: {dest.name}): ' + '; '.join(reasons[:5]))
    if final.exists():
        os.rename(final, res / f'{cid}.bak-{stamp()}')
        log(f'  {cid}: 기존 클립 결과를 .bak-*로 보존')
    os.rename(work, final)
    return meta, records


# ---------- 집계 ----------

def mean_std(values):
    if not values:
        return None, None
    m = math.fsum(values) / len(values)
    return m, math.sqrt(math.fsum((v - m) ** 2 for v in values) / len(values))


def metric_map(records, metric):
    return {r['frame_id']: v for r in records if (v := finite(r.get(metric))) is not None}


def paired_delta(a, b):
    common = sorted(set(a) & set(b))
    if not common:
        return None, 0
    return math.fsum(a[f] - b[f] for f in common) / len(common), len(common)


def summarize_clip(spec, records, status):
    by = {}
    for r in records:
        by.setdefault(r['method'], []).append(r)
    methods = {}
    for method, d in METHOD_DEFS.items():
        st = status.get(method) or {'status': 'missing', 'error': '기록 없음'}
        parent = d['parent']
        entry = {'status': st.get('status'), 'reason': st.get('reason') or st.get('error'), 'parent': parent,
                 'previous': parent if parent not in (None, 'original') else None, 'model': d['model'], 'kind': d['kind'],
                 'chain': chain_of(method), 'label': d['label'], 'label_en': d['label_en']}
        recs = by.get(method) or []
        if not recs:
            entry.update(metrics=None, frames=0)
            methods[method] = entry
            continue
        orig, prev = by.get('original') or [], by.get(entry['previous']) if entry['previous'] else None
        out = {}
        for metric in SUMMARY_METRICS:
            vals = metric_map(recs, metric)
            m, s = mean_std(list(vals.values()))
            e = {'mean': m, 'std': s, 'valid': len(vals), 'total': spec['frame_count'],
                 'delta_original': None, 'delta_original_n': 0, 'delta_previous': None, 'delta_previous_n': 0}
            if method != 'original':
                e['delta_original'], e['delta_original_n'] = paired_delta(vals, metric_map(orig, metric))
            if prev:
                e['delta_previous'], e['delta_previous_n'] = paired_delta(vals, metric_map(prev, metric))
            out[metric] = e
        parent_out = {r['frame_id']: r['output_sha256'] for r in by.get(parent) or []}
        entry.update(metrics=out, frames=len(recs), exact_matches=sum(1 for r in recs if r.get('psnr_exact_match') is True),
                     identical_to_parent=sum(1 for r in recs if parent_out.get(r['frame_id']) == r['output_sha256']))
        methods[method] = entry
    return {'clip_id': spec['id'], 'title': spec['title'], 'reference_type': spec['reference_type'],
            'source_clip_id': spec['source_clip_id'], 'condition': spec['condition'], 'frame_count': spec['frame_count'],
            'fps': spec['fps'], 'methods': methods}


def summary_rows(summary):
    rows = []
    for cid, cs in summary['clips'].items():
        for method, ms in cs['methods'].items():
            base = {'clip_id': cid, 'source_clip_id': cs['source_clip_id'], 'condition': cs['condition'], 'method': method,
                    'status': ms['status'], 'reason': ms.get('reason'), 'parent_method': ms.get('parent'),
                    'exact_matches': ms.get('exact_matches'), 'identical_to_parent': ms.get('identical_to_parent')}
            if not ms.get('metrics'):
                rows.append({**base, 'metric': None})
                continue
            for metric, e in ms['metrics'].items():
                rows.append({**base, 'metric': metric, **e})
    return rows


def group_by_condition(clip_summaries):
    """조건별 macro(소스 클립 동일 가중) 평균."""
    groups = {}
    for cond in CONDITIONS:
        ids = [cid for cid, s in clip_summaries.items() if s['condition'] == cond['key']]
        g = {'label': cond['label'], 'clips': ids, 'methods': {}}
        for method in METHODS:
            ms = {}
            for metric in SUMMARY_METRICS:
                means = [e['mean'] for cid in ids if (e := ((clip_summaries[cid]['methods'][method].get('metrics') or {}).get(metric) or {}))
                         and finite(e.get('mean')) is not None]
                deltas = [e['delta_original'] for cid in ids
                          if (e := ((clip_summaries[cid]['methods'][method].get('metrics') or {}).get(metric) or {}))
                          and finite(e.get('delta_original')) is not None]
                ms[metric] = {'macro_mean': mean_std(means)[0], 'n_clips_valid': len(means), 'n_clips_total': len(ids),
                              'macro_delta_original': mean_std(deltas)[0], 'n_clips_delta_original': len(deltas)}
            g['methods'][method] = {'metrics': ms}
        groups[cond['key']] = g
    return {'definition': '열화 조건별로 소스 클립(주간 11·12) 평균을 단순 평균(클립 동일 가중 macro). Δ원본 = 클립별 공통 프레임 Δ의 macro 평균.',
            'groups': groups}


def build_common(res, records):
    """지표별로 클립의 모든 방식에서 유한값이 있는 frame_id 교집합만으로 비교(참조 제외)."""
    by = {}
    for r in records:
        by.setdefault(r['clip_id'], {}).setdefault(r['method'], {})[r['frame_id']] = r
    out = {'definition': '지표별로 해당 클립의 모든 방식(열화 입력·단일 1차/2차·교차 체인·SR 보조)의 유한값 frame_id 교집합. '
                         '모든 행이 같은 프레임으로 계산됨. 깨끗한 참조 자체는 비교 대상 아님.', 'clips': {}}
    flat = []
    for cid, methods in by.items():
        result = {}
        for metric in QUALITY:
            maps = {m: {i: v for i, r in rs.items() if (v := finite(r.get(metric))) is not None} for m, rs in methods.items()}
            ids = sorted(set.intersection(*(set(x) for x in maps.values()))) if maps else []
            stats = {}
            for m in [x for x in METHODS if x in methods]:
                vals = [maps[m][i] for i in ids]
                mean, std = mean_std(vals)
                delta = math.fsum(maps[m][i] - maps['original'][i] for i in ids) / len(ids) if ids and 'original' in maps else None
                stats[m] = {'mean': mean, 'std': std, 'common_n': len(ids), 'delta_original': delta,
                            'available_n': len(maps[m]), 'total': len(methods[m]), 'best': False}
            valid = [s['mean'] for s in stats.values() if s['mean'] is not None]
            best = (max(valid) if HIGHER_BETTER[metric] else min(valid)) if valid else None
            for m, s in stats.items():
                s['best'] = best is not None and s['mean'] == best
                flat.append({'clip_id': cid, 'method': m, 'metric': metric, **s})
            result[metric] = {'common_frame_ids': ids, 'common_n': len(ids), 'methods': stats}
        out['clips'][cid] = result
    write_json(res / 'common_frame_summary.json', out)
    write_csv(res / 'common_frame_summary.csv', flat,
              ['clip_id', 'method', 'metric', 'mean', 'std', 'common_n', 'delta_original', 'available_n', 'total', 'best'])
    return out


def _fmt(v, digits=3):
    return 'N/A' if finite(v) is None else f'{v:.{digits}f}'


def build_report(res, summary, group, manifest):
    e = html.escape
    parts = ['<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>합성 화질 열화 · 모델 체인 실험 보고서</title>',
             '<style>body{font:14px/1.45 sans-serif;margin:16px;background:#14161a;color:#e6e8eb}table{border-collapse:collapse;margin:6px 0 14px}'
             'th,td{border:1px solid #343a44;padding:3px 8px;text-align:right}th:first-child,td:first-child{text-align:left}'
             'a{color:#7fb2ff}.note{color:#9aa3ae;font-size:12px}</style></head><body>',
             '<h1>합성 화질 열화 7종 × 단일·2차·교차 체인 모델 실험</h1>',
             f'<p class="note">suite {e(SUITE_VERSION)} · 생성 {e(summary["generated_at"])} · 범위 {e(summary["scope"])} · '
             f'전체 suite 완료 {e(str(summary["full_suite"]))}</p><h2>한계</h2><ul>']
    parts += [f'<li>{e(x)}</li>' for x in LIMITATIONS] + ['</ul><h2>열화 조건</h2><table><tr><th>조건</th><th>연산</th><th>설명</th></tr>']
    parts += [f'<tr><td>{e(c["label"])} ({e(c["key"])})</td><td>{e(c["operation"])}</td><td>{e(c["description"])}</td></tr>' for c in CONDITIONS]
    parts.append(f'</table><p class="note">기준 저조도: {e(LOWLIGHT_FORMULA)}. 시드: {e(SEED_RULE)}, base_seed={BASE_SEED}.</p>')
    parts.append('<h2>조건별 macro 평균 (소스 2개)</h2>')
    for ck, g in group['groups'].items():
        if not g['clips']:
            continue
        parts.append(f'<h3>{e(g["label"])}</h3><table><tr><th>방식</th>' + ''.join(f'<th>{e(m)}</th>' for m in QUALITY + ['cumulative_ms']) + '</tr>')
        for method, me in g['methods'].items():
            parts.append(f'<tr><td>{e(METHOD_DEFS[method]["label"])}</td>' +
                         ''.join(f'<td>{_fmt(me["metrics"][k]["macro_mean"])}</td>' for k in QUALITY + ['cumulative_ms']) + '</tr>')
        parts.append('</table>')
    parts.append('<h2>클립별 평균 (mean ± std, 전체 유효 프레임)</h2>')
    for cid, cs in summary['clips'].items():
        parts.append(f'<h3>{e(cs["title"])} <span class="note">({e(cid)})</span></h3><table><tr><th>방식</th><th>상태</th>' +
                     ''.join(f'<th>{e(m)}</th>' for m in SUMMARY_METRICS) + '</tr>')
        for method, ms in cs['methods'].items():
            mm = ms.get('metrics') or {}
            cells = ''.join(f'<td>{_fmt((mm.get(k) or {}).get("mean"))} ± {_fmt((mm.get(k) or {}).get("std"))}</td>' for k in SUMMARY_METRICS)
            parts.append(f'<tr><td>{e(ms["label"])}</td><td>{e(str(ms["status"]))}</td>{cells}</tr>')
        parts.append('</table><p>' + ' · '.join(f'<a href="{e(cid)}/{e(name)}">{e(name)}</a>' for name in COMPARISONS) +
                     f' · <a href="{e(cid)}/mosaic_mid.png">mosaic_mid.png</a></p>')
    parts.append('<p class="note">시간: step_ms = 모델 호출만(IQA·저장 제외), cumulative_ms = 부모 누적 측정값 + 자기 단계. '
                 '탐지 통계는 detection/summary.csv 참고(정답 GT 없음, 정확도 아님).</p></body></html>')
    tmp = res / 'report.html.tmp'
    tmp.write_text('\n'.join(parts), encoding='utf-8')
    os.replace(tmp, res / 'report.html')


def backup_aggregates(res, log):
    present = [f for f in AGGREGATE_FILES if (res / f).exists()]
    if not present:
        return None
    dest = res / f'.bak-aggregate-{stamp()}'
    dest.mkdir()
    for f in present:
        os.replace(res / f, dest / f)
    log(f'이전 집계 파일 {len(present)}개를 {dest.name}/로 보존(완료 표시 제거)')
    return dest


# ---------- 진입점 ----------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='합성 화질 열화 7종 × 단일/2차/교차 체인 실험 runner (CPU)')
    ap.add_argument('--source-experiment', required=True, help='기존 실험 root(results/inputs_manifest.json, 읽기 전용)')
    ap.add_argument('--assets', required=True, help='모델·IQA·YOLO 가중치 assets JSON(로컬 절대 경로)')
    ap.add_argument('--output', required=True, help='새 실험 root(기존 실험과 달라야 함)')
    ap.add_argument('--clip-id', action='append', default=None, help='처리할 클립 id(<source>-<condition>, 여러 번/쉼표)')
    ap.add_argument('--frames', type=int, default=None, help='앞에서부터 N프레임만(부분 실행, 전체 suite 아님)')
    ap.add_argument('--smoke', action='store_true', help=f'1클립·{SMOKE_FRAMES}프레임 스모크(전체 suite 아님)')
    ap.add_argument('--skip-detection', action='store_true', help='YOLO 탐지를 건너뜀(전체 suite 완료로 표시하지 않음)')
    return ap.parse_args(argv)


def _inside(a, b):
    return a == b or b in a.parents


def main(argv=None, *, ctx=None, writer_factory=None, detection_build=None, clock=time.perf_counter, log=print):
    args = parse_args(argv)
    source_root, out_root = Path(args.source_experiment).resolve(), Path(args.output).resolve()
    assets_path = Path(args.assets).resolve()
    if _inside(out_root, source_root) or _inside(source_root, out_root):
        raise SystemExit('--output은 기존 실험 root와 겹치면 안 됩니다(기존 결과 덮어쓰기 금지)')
    sources, source_manifest_sha = load_sources(source_root)
    for s in sources:
        if _inside(Path(s['reference_dir']).resolve(), out_root):
            raise SystemExit('--output 안에 소스 참조 폴더가 있습니다')
    frames = SMOKE_FRAMES if args.smoke and args.frames is None else args.frames
    if args.smoke and frames > SMOKE_FRAMES:
        raise SystemExit(f'--smoke는 최대 {SMOKE_FRAMES}프레임입니다')
    specs = build_specs(sources, frames)
    by_id = {s['id']: s for s in specs}
    wanted = [v for item in (args.clip_id or []) for v in item.split(',') if v]
    unknown = [v for v in wanted if v not in by_id]
    if unknown:
        raise SystemExit(f'알 수 없는 --clip-id: {unknown} (예: {specs[0]["id"]})')
    selected = [by_id[v] for v in dict.fromkeys(wanted)] or specs
    if args.smoke:
        selected = selected[:1]
    full_scope = not args.smoke and frames is None and len(selected) == len(specs) == len(sources) * len(CONDITIONS)
    scope = 'smoke' if args.smoke else 'full' if full_scope else 'subset'

    if out_root.exists() and any(out_root.iterdir()) and not (out_root / MARKER).is_file():
        raise SystemExit(f'{out_root}: 비어 있지 않은데 {MARKER}가 없습니다(다른 폴더에 쓰지 않음)')
    res = out_root / 'results'
    res.mkdir(parents=True, exist_ok=True)
    if not (out_root / MARKER).is_file():
        write_json(out_root / MARKER, {'suite_version': SUITE_VERSION, 'source_experiment': str(source_root), 'created_at': now_iso()})
    backup_aggregates(res, log)

    from .models import load_assets_config
    assets = load_assets_config(assets_path)
    env, code, assets_fp = environment_info(), code_hashes(), assets_fingerprint(assets)
    ctx = ctx or Context(assets)
    writer_factory = writer_factory or det.FfmpegWriter
    if writer_factory is det.FfmpegWriter and not shutil.which('ffmpeg'):
        raise SystemExit('ffmpeg를 찾을 수 없습니다(PATH)')
    run = {'suite_version': SUITE_VERSION, 'run_status': 'running', 'scope': scope, 'started_at': now_iso(),
           'argv': sys.argv if argv is None else ['build_degradation_experiment.py'] + list(argv),
           'source_experiment': str(source_root), 'source_manifest_sha256': source_manifest_sha,
           'assets_path': str(assets_path), 'assets_sha256': sha256_file(assets_path), 'assets_fingerprint': assets_fp,
           'code_sha256': code, 'environment': env, 'settings': SETTINGS, 'selected_clips': [s['id'] for s in selected],
           'frames': frames, 'passes': 2, 'methods': METHOD_DEFS, 'failures': []}
    failures, metas, all_records = [], {}, []

    def write_meta(status, extra=None):
        run['run_status'] = status
        run['models'] = dict(getattr(ctx, 'model_info', {}) or {})
        if hasattr(ctx, 'describe_metrics'):
            run.update(ctx.describe_metrics())
        run['failures'] = failures
        meta = {'run': run, 'suite_version': SUITE_VERSION, 'passes': 2, 'methods': METHOD_DEFS, 'conditions': CONDITIONS,
                'limitations': LIMITATIONS,
                'clips': {cid: {k: m.get(k) for k in ('status', 'completed_at', 'identity_sha256', 'method_status', 'model_info',
                                                       'chain_problems', 'chain_digests', 'videos', 'video_errors')}
                          for cid, m in metas.items()}, **(extra or {})}
        write_json(res / 'run_metadata.json', meta)

    refs = {}
    try:
        for s in sources:
            if any(sp['source_clip_id'] == s['id'] for sp in selected):
                refs[s['id']] = prepare_reference(s, res)
        iqa, lpips = ctx.iqa(), ctx.lpips()
        bad = [n for n in NR if not ((getattr(iqa, 'status', {}) or {}).get(n) or {}).get('available')]
        if bad or not getattr(lpips, 'available', False):
            raise ClipError(f'IQA 사용 불가: {bad or ""} {"" if getattr(lpips, "available", False) else "LPIPS: " + str(getattr(lpips, "reason", ""))}')
    except ClipError as e:
        failures.append(_err(e))
        write_meta('failed')
        log(f'실패: {e}')
        return 1
    for spec in selected:
        ref = refs[spec['source_clip_id']]
        ident = clip_identity(spec, assets_fp, code, env)
        try:
            meta, recs = process_clip(ctx, spec, ref, res, ident, writer_factory, log, clock)
        except Exception as e:
            failures.append(f'{spec["id"]}: {_err(e)}')
            log(f'! {spec["id"]} 실패: {_err(e)}')
            continue
        metas[spec['id']] = meta
        all_records += recs
    if failures:
        write_meta('failed')
        for f in failures:
            log(f'  실패: {f}')
        return 1

    # 지표 집계(모든 클립 완료 후 한 번). summary.json은 탐지까지 끝난 뒤 마지막에 쓴다.
    manifest_clips = []
    for spec in selected:
        m = metas[spec['id']]
        manifest_clips.append({**spec, 'input_dir': str(res / spec['id'] / 'original'), 'input_png_sha256': m['input_png_sha256'],
                               'input_array_sha256': [f['degraded_array_sha256'] for f in m['degradation_frames']],
                               'reference_dir': str(refs[spec['source_clip_id']]['dir']),
                               'reference_array_sha256': refs[spec['source_clip_id']]['array_sha256'][:spec['frame_count']],
                               'degradation_frames': m['degradation_frames']})
    manifest = {'suite_version': SUITE_VERSION, 'clips': manifest_clips, 'conditions': CONDITIONS, 'methods': METHOD_DEFS,
                'settings': SETTINGS, 'limitations': LIMITATIONS,
                'provenance': {'source_experiment': str(source_root), 'source_manifest_sha256': source_manifest_sha}}
    write_records(res / 'frames.jsonl', all_records)
    write_csv(res / 'frames.csv', all_records, FRAME_FIELDS)
    write_json(res / 'inputs_manifest.json', manifest)
    clip_summaries = {spec['id']: summarize_clip(spec, [r for r in all_records if r['clip_id'] == spec['id']],
                                                 metas[spec['id']]['method_status']) for spec in selected}
    common = build_common(res, all_records)
    group = group_by_condition(clip_summaries)
    write_json(res / 'group_summary.json', group)
    write_csv(res / 'group_summary.csv', [{'condition': ck, 'method': m, 'metric': k, **e}
                                          for ck, g in group['groups'].items() for m, me in g['methods'].items()
                                          for k, e in me['metrics'].items()], GROUP_FIELDS)
    global_problems = verify_chain(all_records)
    chain = {'ok': not global_problems, 'problems': global_problems[:50]}
    if global_problems:
        failures.append(f'체인 검증 실패 {len(global_problems)}건')
        write_meta('failed', {'chain_verification': chain})
        return 1
    write_meta('metrics_complete', {'chain_verification': chain, 'manifest_sha256': sha256_file(res / 'inputs_manifest.json'),
                                    'frames_jsonl_sha256': sha256_file(res / 'frames.jsonl')})

    detection = {'status': 'skipped'}
    if not args.skip_detection:
        try:
            out = (detection_build or det.build)(out_root, assets_path, code_files=(ROOT / CODE_FILES[0], ROOT / CODE_FILES[1]), log=log)
            s = out['summary']
            if s.get('status') != 'complete' or s.get('source_frames_sha256') != sha256_file(res / 'frames.jsonl'):
                raise RuntimeError('탐지 요약이 완료 상태가 아니거나 현재 frames.jsonl과 다릅니다')
            detection = {'status': 'complete', 'reused': out['reused'], 'total_frames': s.get('total_frames'),
                         'identity': s.get('identity')}
        except Exception as e:
            failures.append(f'detection: {_err(e)}')
            write_meta('failed', {'chain_verification': chain})
            log(f'탐지 실패: {_err(e)}')
            return 1

    summary = {'generated_at': now_iso(), 'suite_version': SUITE_VERSION, 'run_status': 'complete', 'scope': scope,
               'full_suite': full_scope and detection['status'] == 'complete', 'detection_status': detection['status'],
               'passes': 2, 'metrics': SUMMARY_METRICS, 'higher_is_better': HIGHER_BETTER,
               'methods': {m: {k: d[k] for k in ('parent', 'model', 'kind', 'label', 'label_en')} | {'chain': chain_of(m)}
                           for m, d in METHOD_DEFS.items()},
               'conditions': {c['key']: {k: c[k] for k in ('label', 'label_en', 'params', 'operation', 'description')} for c in CONDITIONS},
               'limitations': LIMITATIONS,
               'definition': {'std': '모표준편차(ddof=0)', 'valid': '유한값 프레임 수', 'total': '클립 frame_count',
                              'original': '열화 입력(깨끗한 참조에 합성 열화를 적용한 모델 입력). 참조 자체는 모델 입력으로 쓰지 않음',
                              'reference': '깨끗한 참조원본(합성 열화 전): FR 지표 기준이며 탐지 박스 정답 아님',
                              'delta_original': '같은 frame_id에서 둘 다 유한한 프레임만으로 mean(방식-열화 입력)',
                              'delta_previous': '같은 frame_id 공통 프레임으로 mean(방식 - 부모 방식): 2차는 1차, 교차 체인은 첫 모델 1차',
                              'enhance_ms': 'step_ms: 이 단계 모델 호출만(perf_counter, IQA·저장 제외, 워밍업 제외)',
                              'cumulative_ms': '부모 cumulative_ms(측정값) + 이 단계 step_ms. 교차 체인은 첫 모델 1차 시간 + 둘째 모델 시간',
                              'exact_matches': 'PSNR MSE=0 프레임 수(psnr 평균 제외)',
                              'identical_to_parent': '출력 배열 해시가 부모와 같은 프레임 수'},
               'clips': clip_summaries}
    write_csv(res / 'summary.csv', summary_rows(summary), SUMMARY_FIELDS)
    build_report(res, summary, group, manifest)
    run['finished_at'] = now_iso()
    write_meta('complete', {'chain_verification': chain, 'detection': detection,
                            'manifest_sha256': sha256_file(res / 'inputs_manifest.json'),
                            'frames_jsonl_sha256': sha256_file(res / 'frames.jsonl'),
                            'common_frame_definition': common['definition']})
    write_json(res / 'summary.json', summary)   # 완료 표시는 마지막
    log(f'완료({scope}): {res / "report.html"}' + ('' if summary['full_suite'] else ' — 전체 suite 아님(UI/API에서 완료로 표시하지 않음)'))
    return 0
