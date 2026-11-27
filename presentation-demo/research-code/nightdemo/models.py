"""로컬 asset config 기반 모델 로더. 어떤 것도 다운로드하지 않는다.

assets JSON 예:
  {"zerodce": {"source": ".../zero_model.py", "weights": ".../zero.pth", "output_index": 0},
   "sci": {"source": ".../sci_model.py", "weights": ".../sci.pt"},
   "realesrgan": {"source": ".../srvgg_arch.py", "weights": ".../real.pth"},
   "yolo": {"weights": ".../yolo26n.pt"},
   "iqa": {"niqe": {"weights": ".../niqe.mat"}, "brisque": {"weights": ".../brisque.pth"}},
   "lpips": {"backbone_weights": ".../alexnet.pth"}}
상대 경로는 config 파일이 있는 폴더 기준이다. 모든 추론은 CPU, 입력 프레임별 독립 처리다.
"""
import functools
import hashlib
import importlib.util
import json
import math
from pathlib import Path

from .manifest import sha256_file

ENHANCERS = ['zerodce', 'sci', 'realesrgan']
PATH_KEYS = {'source', 'weights', 'backbone_weights', 'linear_weights'}
# 사용자 조절 설정. blend는 '출력 혼합 강도'(%): 모델 출력과 입력 프레임의 선형 혼합이며 모델 내부 파라미터가 아니다.
# YOLO 설정(conf/iou/imgsz)은 파이프라인 설정의 같은 이름 키를 쓴다(원본과 모든 변형에 동일 적용).
BLEND_RANGE = (0, 100)
ESRGAN_SCALES = (2, 4)
ESRGAN_NATIVE_SCALE = 4
YOLO_RANGES = {'conf': (0.01, 0.99, 3), 'iou': (0.05, 0.95, 3)}
YOLO_IMGSZ = (320, 480, 640)
YOLO_DEFAULTS = {'conf': 0.25, 'iou': 0.7, 'imgsz': 640}
LIMITATIONS = {
    'zerodce': ['저조도 밝기 곡선 추정 전용(scale_factor=1)', '프레임 독립 처리라 시간적 일관성(밝기 깜빡임) 보장 없음',
                '어두운 영역 노이즈가 함께 증폭될 수 있음'],
    'sci': ['저조도 조명 추정 전용(inference network만 사용)', '프레임 독립 처리라 시간적 일관성 보장 없음',
            '가중치 난이도(easy/medium/difficult)에 따라 결과가 크게 달라짐'],
    'realesrgan': ['realesr-general-x4v3는 일반 복원/4배 업스케일 모델이며 야간 밝기 개선 모델이 아님',
                   '출력 해상도가 입력의 4배라 원본·타 모델과 NIQE/BRISQUE 직접 비교에 한계가 있음',
                   'denoise_strength용 wdn 가중치 블렌딩은 사용하지 않음', 'CPU에서 느림'],
}


def _resolve(value, base):
    p = Path(value)
    return (p if p.is_absolute() else base / p).resolve()


def load_assets_config(path):
    """assets JSON을 읽어 경로를 config 기준 절대 경로로 바꾼다. 섹션 누락은 로드 시점의 모델 오류로 다룬다."""
    path = Path(path)
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict):
        raise ValueError('assets config는 JSON 객체여야 합니다')
    base = path.resolve().parent

    def convert(node):
        if isinstance(node, dict):
            return {k: (_resolve(v, base) if k in PATH_KEYS and isinstance(v, str) else
                        {n: _resolve(w, base) for n, w in v.items() if isinstance(w, str)} if k == 'weights_options' and isinstance(v, dict)
                        else convert(v)) for k, v in node.items()}
        return node
    return convert(data)


def sci_weight_options(assets):
    """{라벨: 경로}. 실제로 파일이 있는 가중치만 선택 가능하다. weights_options가 없으면 weights 하나만(라벨=파일 이름)."""
    sec = assets.get('sci') or {}
    opts = dict(sec.get('weights_options') or {})
    if sec.get('weights') and not opts:
        opts = {Path(sec['weights']).stem: sec['weights']}
    return {k: Path(v) for k, v in opts.items() if Path(v).is_file()}


def default_sci_weights(assets):
    opts, w = sci_weight_options(assets), (assets.get('sci') or {}).get('weights')
    for label, path in opts.items():
        if w and Path(path).resolve() == Path(w).resolve():
            return label
    return next(iter(opts), None)


def default_model_settings(assets):
    return {'zerodce': {'blend': 100}, 'sci': {'blend': 100, 'weights': default_sci_weights(assets)},
            'realesrgan': {'scale': ESRGAN_NATIVE_SCALE}}


def _int_in(name, v, lo, hi):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f'{name}은 {lo}~{hi} 정수여야 합니다: {v!r}')
    return v


def _num_in(name, v, lo, hi, digits):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f'{name}은 {lo}~{hi} 숫자여야 합니다: {v!r}')
    return round(float(v), digits)


def normalize_tuning(raw, assets):
    """요청된 설정을 엄격히 검증해 (model_settings, yolo)로 돌려준다. 빠진 값은 기본값, 모르는 키/구역은 거부한다.

    입력은 숫자/고정 선택지/등록된 SCI 가중치 라벨뿐이며 파일 경로나 명령은 받지 않는다.
    """
    raw = {} if raw is None else raw
    if not isinstance(raw, dict):
        raise ValueError('settings는 객체여야 합니다')
    allowed = {'zerodce': {'blend'}, 'sci': {'blend', 'weights'}, 'realesrgan': {'scale'}, 'yolo': {'conf', 'iou', 'imgsz'}}
    for sec, vals in raw.items():
        if sec not in allowed:
            raise ValueError(f'알 수 없는 설정 구역: {sec!r}')
        if not isinstance(vals, dict):
            raise ValueError(f'설정 구역 {sec}는 객체여야 합니다')
        extra = set(vals) - allowed[sec]
        if extra:
            raise ValueError(f'알 수 없는 설정 키: {sec}.{sorted(extra)[0]}')
    ms, g = default_model_settings(assets), lambda sec, k: (raw.get(sec) or {}).get(k)
    for name in ('zerodce', 'sci'):
        if g(name, 'blend') is not None:
            ms[name]['blend'] = _int_in(f'{name}.blend', g(name, 'blend'), *BLEND_RANGE)
    label = g('sci', 'weights')
    if label is not None:
        opts = sci_weight_options(assets)
        if not isinstance(label, str) or label not in opts:
            raise ValueError(f'sci.weights는 준비된 가중치 {sorted(opts)} 중 하나여야 합니다: {label!r}')
        ms['sci']['weights'] = label
    scale = g('realesrgan', 'scale')
    if scale is not None:
        if isinstance(scale, bool) or scale not in ESRGAN_SCALES:
            raise ValueError(f'realesrgan.scale은 {list(ESRGAN_SCALES)} 중 하나여야 합니다: {scale!r}')
        ms['realesrgan']['scale'] = int(scale)
    yolo = dict(YOLO_DEFAULTS)
    for k, (lo, hi, nd) in YOLO_RANGES.items():
        if g('yolo', k) is not None:
            yolo[k] = _num_in(f'yolo.{k}', g('yolo', k), lo, hi, nd)
    if g('yolo', 'imgsz') is not None:
        sz = g('yolo', 'imgsz')
        if isinstance(sz, bool) or sz not in YOLO_IMGSZ:
            raise ValueError(f'yolo.imgsz는 {list(YOLO_IMGSZ)} 중 하나여야 합니다: {sz!r}')
        yolo['imgsz'] = int(sz)
    return ms, yolo


def assets_fingerprint(assets):
    """cache identity용: 모델/IQA 파일의 sha256. 없거나 누락된 파일은 None."""
    out = {}
    for name in ENHANCERS + ['yolo']:
        sec = assets.get(name) or {}
        out[name] = {k: (sha256_file(sec[k]) if sec.get(k) else None) for k in ('source', 'weights')}
        out[name]['output_index'] = sec.get('output_index')
    for name in ('niqe', 'brisque'):
        w = ((assets.get('iqa') or {}).get(name) or {}).get('weights')
        out[name] = {'weights': sha256_file(w) if w else None}
    lp = assets.get('lpips') or {}
    out['lpips'] = {k: (sha256_file(lp[k]) if lp.get(k) else None) for k in ('backbone_weights', 'linear_weights')}
    return out


def _import_source(path):
    path = Path(path)
    name = 'nightdemo_src_' + hashlib.sha1(str(path).encode()).hexdigest()[:10]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _require(sec, *keys, what):
    if not isinstance(sec, dict):
        raise ValueError(f'assets config에 "{what}" 섹션이 없습니다')
    for k in keys:
        if not sec.get(k):
            raise ValueError(f'assets config "{what}.{k}"가 없습니다')
        if not Path(sec[k]).is_file():
            raise FileNotFoundError(f'{what}.{k} 파일이 없습니다(자동 다운로드하지 않음): {sec[k]}')


def _state_dict(torch, path, prefer=('params_ema', 'params', 'state_dict', 'model')):
    obj = torch.load(str(path), map_location='cpu', weights_only=True)
    if isinstance(obj, dict):
        for key in prefer:
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    return {(k[7:] if k.startswith('module.') else k): v for k, v in obj.items()}


def to_tensor(torch, bgr):
    import numpy as np
    rgb = np.ascontiguousarray(bgr[..., ::-1])
    return torch.from_numpy(rgb).float().div(255.0).permute(2, 0, 1).unsqueeze(0)


def to_bgr(tensor):
    import numpy as np
    arr = tensor.detach().squeeze(0).clamp(0, 1).mul(255.0).round().byte().permute(1, 2, 0).cpu().numpy()
    return np.ascontiguousarray(arr[..., ::-1])


class Enhancer:
    """BGR uint8 한 장을 받아 BGR uint8 한 장을 돌려주는 독립 추론 래퍼.

    blend(0~1): 모델 출력과 입력 프레임의 선형 혼합 비율(1=모델 출력 그대로, 0=입력). 1이면 혼합 코드를 거치지 않아
    설정 기능 추가 전과 출력이 같다. out_scale: 출력 배율(None이면 모델 고유 배율 그대로). 모델 고유 배율보다 작으면
    고유 배율 추론 결과를 INTER_AREA로 축소한다.
    """

    def __init__(self, torch, net, kind, output_index=None):
        self.torch, self.net, self.kind, self.output_index = torch, net.eval(), kind, output_index
        self.blend, self.out_scale = 1.0, None

    def configure(self, blend=None, scale=None):
        if blend is not None:
            self.blend = float(blend)
        if scale is not None:
            self.out_scale = None if scale == ESRGAN_NATIVE_SCALE else int(scale)

    def __call__(self, bgr):
        torch = self.torch
        x = to_tensor(torch, bgr)
        with torch.inference_mode():
            out = self.net(x)
            if isinstance(out, (tuple, list)):
                out = out[self.output_index if self.output_index is not None else -1]
        if self.kind == 'zerodce':
            lo, hi = float(out.min()), float(out.max())
            if out.shape != x.shape or lo < -1e-3 or hi > 1 + 1e-3:
                raise RuntimeError(f'Zero-DCE 출력이 enhanced 이미지로 보이지 않습니다(범위 {lo:.3f}~{hi:.3f}, '
                                   f'shape {tuple(out.shape)}): assets "zerodce.output_index" 확인 필요')
        if self.blend < 1.0:
            if out.shape != x.shape:
                raise RuntimeError('출력 혼합은 입력과 같은 크기의 출력에만 적용할 수 있습니다')
            out = out.clamp(0, 1) * self.blend + x * (1.0 - self.blend)
        img = to_bgr(out)
        if self.out_scale is not None and self.kind == 'realesrgan':
            h, w = bgr.shape[:2]
            img = _resize_area(img, (w * self.out_scale, h * self.out_scale))
        return img


def _resize_area(img, size):
    import cv2
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _build_zerodce(torch, sec):
    _require(sec, 'source', 'weights', what='zerodce')
    mod = _import_source(sec['source'])
    net = mod.enhance_net_nopool(1)
    net.load_state_dict(_state_dict(torch, sec['weights']))
    # Zero-DCE++ 공식 forward는 (enhanced, x_r)을 돌려준다고 알려져 있어 기본 0번을 쓴다. 출력 범위로 재검증한다.
    return Enhancer(torch, net, 'zerodce', sec.get('output_index', 0))


def _build_sci(torch, sec):
    _require(sec, 'source', 'weights', what='sci')
    mod = _import_source(sec['source'])
    if hasattr(mod, 'Finetunemodel'):
        net = mod.Finetunemodel(str(sec['weights']))
        return Enhancer(torch, net, 'sci', sec.get('output_index', -1))  # (i, r): r이 enhanced

    class FromIllumination(torch.nn.Module):
        def __init__(self, enhance):
            super().__init__()
            self.enhance = enhance

        def forward(self, x):
            i = self.enhance(x)
            return i, torch.clamp(x / i, 0, 1)
    enhance = mod.EnhanceNetwork(layers=1, channels=3)
    state = {k[len('enhance.'):] if k.startswith('enhance.') else k: v for k, v in _state_dict(torch, sec['weights']).items()}
    enhance.load_state_dict({k: v for k, v in state.items() if k in enhance.state_dict()})
    return Enhancer(torch, FromIllumination(enhance), 'sci', -1)


def _build_realesrgan(torch, sec):
    _require(sec, 'source', 'weights', what='realesrgan')
    mod = _import_source(sec['source'])
    net = mod.SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type='prelu')
    net.load_state_dict(_state_dict(torch, sec['weights']), strict=True)
    return Enhancer(torch, net, 'realesrgan', None)


class YoloDetector:
    """ultralytics YOLO를 ndarray(BGR) 입력으로 호출한다. 고정 설정: conf/iou/imgsz/device."""

    def __init__(self, weights, conf, iou, imgsz, device):
        from ultralytics import YOLO  # 선택 의존성
        self.model = YOLO(str(weights))
        self.conf, self.iou, self.imgsz, self.device = conf, iou, imgsz, device
        self.observed_device = None

    def configure(self, conf=None, iou=None, imgsz=None):
        if conf is not None:
            self.conf = conf
        if iou is not None:
            self.iou = iou
        if imgsz is not None:
            self.imgsz = imgsz

    def __call__(self, bgr):
        r = self.model.predict(bgr, conf=self.conf, iou=self.iou, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        observed = getattr(getattr(self.model, 'predictor', None), 'device', None)
        self.observed_device = None if observed is None else str(observed)
        return [{'class_id': int(c), 'class_name': r.names[int(c)], 'xyxy': [float(v) for v in xyxy.tolist()],
                 'confidence': float(s)} for xyxy, c, s in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf)]


def _versions():
    import importlib.metadata as md
    out = {}
    for name in ('torch', 'torchvision', 'ultralytics', 'numpy', 'opencv-python', 'pyiqa', 'lpips'):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


@functools.lru_cache(maxsize=1)
def package_versions():
    """cache identity용 패키지 버전(프로세스 안에서 한 번만 조회)."""
    return _versions()


def load_models(assets, settings):
    """{'enhancers': {name: Enhancer|None}, 'detector': YoloDetector|None, 'info': {name: {...}}}를 반환한다.

    각 모델은 독립적으로 로드하며 실패하면 info[name]['status']='failed'와 사유를 남긴다.
    """
    versions = _versions()
    info, enhancers, detector, sci_variants = {}, {}, None, {}
    builders = {'zerodce': _build_zerodce, 'sci': _build_sci, 'realesrgan': _build_realesrgan}
    torch = None
    try:
        import torch
        torch.set_num_threads(settings['torch_threads'])
    except ImportError as e:
        torch_error = f'torch를 불러올 수 없습니다: {e}'
    for name in ENHANCERS + ['yolo']:
        sec = assets.get(name) or {}
        info[name] = {'status': 'failed', 'error': None, 'device': settings['device'],
                      'weights_path': str(sec['weights']) if sec.get('weights') else None,
                      'weights_sha256': sha256_file(sec['weights']) if sec.get('weights') else None,
                      'source_path': str(sec['source']) if sec.get('source') else None,
                      'source_sha256': sha256_file(sec['source']) if sec.get('source') else None,
                      'versions': {k: versions[k] for k in (('torch', 'ultralytics') if name == 'yolo' else ('torch',))},
                      'limitations': LIMITATIONS.get(name, ['YOLO26n 고정 탐지기: conf/iou/imgsz/device를 모든 변형에 동일 적용'])}
        try:
            if name == 'yolo':
                _require(sec, 'weights', what='yolo')
                detector = YoloDetector(sec['weights'], settings['conf'], settings['iou'], settings['imgsz'], settings['device'])
                info[name]['config'] = {k: settings[k] for k in ('conf', 'iou', 'imgsz', 'device')}
            else:
                if torch is None:
                    raise ImportError(torch_error)
                enhancers[name] = builders[name](torch, sec)
                info[name]['torch_threads'] = settings['torch_threads']
                if name == 'sci' and default_sci_weights(assets):
                    info[name]['weights_label'] = default_sci_weights(assets)
                    sci_variants[info[name]['weights_label']] = enhancers[name]
            info[name]['status'] = 'ok'
        except Exception as e:  # 모델별 실패를 기록하고 나머지는 계속한다
            info[name]['error'] = f'{type(e).__name__}: {e}'
            enhancers.setdefault(name, None)
    return {'enhancers': enhancers, 'detector': detector, 'info': info, 'torch': torch, 'sci_variants': sci_variants}


def configure_models(models, assets, settings):
    """settings의 model_settings/conf/iou/imgsz를 로드된 모델에 적용하고 결과에 남길 config를 info에 기록한다.

    model_settings가 없으면 기본값(혼합 100%, SCI 기본 가중치, Real-ESRGAN 4배)이다. 가짜/함수형 모델은 건너뛴다.
    """
    custom = settings.get('model_settings') or {}
    ms = {k: {**v, **(custom.get(k) or {})} for k, v in default_model_settings(assets).items()}
    enh, info = models['enhancers'], models['info']
    for name in ('zerodce', 'sci'):
        if hasattr(enh.get(name), 'configure'):
            enh[name].configure(blend=ms[name]['blend'] / 100)
            info[name]['config'] = {'output_blend_percent': ms[name]['blend']}
    label = ms['sci']['weights']
    if label and info['sci']['status'] == 'ok' and hasattr(enh.get('sci'), 'configure'):
        if label not in models['sci_variants']:
            sec = assets['sci']
            models['sci_variants'][label] = _build_sci(models['torch'], {**sec, 'weights': sci_weight_options(assets)[label]})
        enh['sci'] = models['sci_variants'][label]
        enh['sci'].configure(blend=ms['sci']['blend'] / 100)
        path = sci_weight_options(assets)[label]
        info['sci'].update(weights_label=label, weights_path=str(path), weights_sha256=sha256_file(path))
        info['sci']['config'] = {'output_blend_percent': ms['sci']['blend'], 'weights_label': label}
    if hasattr(enh.get('realesrgan'), 'configure'):
        scale = ms['realesrgan']['scale']
        enh['realesrgan'].configure(scale=scale)
        info['realesrgan']['config'] = {'output_scale': scale, 'native_scale': ESRGAN_NATIVE_SCALE,
                                        'downscaled_from_native': scale != ESRGAN_NATIVE_SCALE}
    det = models['detector']
    if hasattr(det, 'configure'):
        det.configure(conf=settings['conf'], iou=settings['iou'], imgsz=settings['imgsz'])
        info['yolo']['config'] = {k: settings[k] for k in ('conf', 'iou', 'imgsz', 'device')}
