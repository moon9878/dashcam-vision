"""화질(NIQE/BRISQUE/PSNR/SSIM/LPIPS)과 탐지(P/R/F1/AP) 지표.

화질 NR 지표(NIQE, BRISQUE)는 pyiqa(CPU, 명시 weights 경로)로 계산하며 모든 변형에 같은 옵션을 쓴다.
탐지 평가는 GT가 있을 때만 하며 박스는 각자 이미지 크기로 0~1 정규화해 비교한다.
"""
import json
import math
from pathlib import Path

QUALITY_METRICS = ['niqe', 'brisque', 'psnr', 'ssim', 'lpips']
IOU_THRESHOLDS = [0.5 + 0.05 * i for i in range(10)]
NO_REFERENCE = '참조 없음(같은 장면을 정상 조도로 찍은 정답 영상이 manifest에 없음: 실제 야간 영상은 보통 짝이 없음)'
NO_GT = '정답 라벨 없음'


# ---------- 참조 기반 ----------

def psnr(a, b):
    """PSNR(dB, 0~255 입력). 완전 일치(MSE=0)이면 math.inf를 돌려준다: 호출 쪽이 JSON 안전한 exact_match 표현으로 바꾼다."""
    import numpy as np
    mse = float(np.mean((a.astype('float64') - b.astype('float64')) ** 2))
    return math.inf if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def ssim(a, b):
    """가우시안(11x11, σ=1.5) SSIM을 채널별로 구해 평균한다(Wang 2004, 0~255 입력)."""
    import cv2
    import numpy as np
    a, b = a.astype('float64'), b.astype('float64')
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]
    if min(a.shape[:2]) < 11:
        raise ValueError('SSIM은 변이 11px 이상이어야 합니다')
    scores = []
    for ch in range(a.shape[2] if a.ndim == 3 else 1):
        x, y = (a[..., ch], b[..., ch]) if a.ndim == 3 else (a, b)
        mx, my = blur(x), blur(y)
        sxx, syy, sxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
        scores.append(np.mean(((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))))
    return float(np.mean(scores))


class LpipsMetric:
    """LPIPS v0.1(alex)를 로컬 가중치 두 개로 직접 구성한다(다운로드·lpips 패키지 불필요).

    backbone_weights: torchvision AlexNet ImageNet 가중치(alexnet-owt-7be5be79.pth)
    linear_weights:   LPIPS v0.1 보정 선형층(LPIPS_v0.1_alex-df73285e.pth, lin0~lin4)
    계산식은 Zhang et al. 2018 공식 구현과 같다: 스케일링 → AlexNet relu1~5 특징 → 채널 단위 정규화
    → 차이 제곱 → 1x1 선형층 → 공간 평균 → 5개 층 합. 불가능하면 available=False와 사유.
    """
    SLICES = [(0, 2), (2, 5), (5, 8), (8, 10), (10, 12)]  # AlexNet features에서 relu1~relu5까지
    SHIFT, SCALE = (-.030, -.088, -.188), (.458, .448, .450)

    def __init__(self, cfg):
        self.available, self.reason, self.net = False, None, None
        cfg = cfg or {}
        try:
            import torch
            import torchvision
        except ImportError as e:
            self.reason = f'LPIPS 계산에 필요한 torch/torchvision 없음: {e}'
            return
        paths = {k: cfg.get(k) for k in ('backbone_weights', 'linear_weights')}
        missing = [k for k, v in paths.items() if not v or not Path(v).is_file()]
        if missing:
            self.reason = f'LPIPS 가중치 경로 미설정/없음({", ".join(missing)}; 자동 다운로드 차단)'
            return
        try:
            alex = torchvision.models.alexnet(weights=None)
            alex.load_state_dict(torch.load(str(paths['backbone_weights']), map_location='cpu', weights_only=True))
            lin = torch.load(str(paths['linear_weights']), map_location='cpu', weights_only=True)
            self.lins = [lin[f'lin{i}.model.1.weight'].float() for i in range(5)]
            feats = alex.features.eval()
            self.slices = [torch.nn.Sequential(*[feats[i] for i in range(lo, hi)]) for lo, hi in self.SLICES]
            for i, (sl, w) in enumerate(zip(self.slices, self.lins)):
                ch = [m for m in sl if isinstance(m, torch.nn.Conv2d)][-1].out_channels
                if w.shape != (1, ch, 1, 1):
                    raise ValueError(f'lin{i} 모양 {tuple(w.shape)}가 AlexNet 층 채널 {ch}와 맞지 않음')
            self.shift = torch.tensor(self.SHIFT).view(1, 3, 1, 1)
            self.scale = torch.tensor(self.SCALE).view(1, 3, 1, 1)
            self.torch, self.available = torch, True
        except Exception as e:
            self.reason = f'LPIPS 초기화 실패: {type(e).__name__}: {e}'

    def _features(self, x):
        x, out = (x - self.shift) / self.scale, []
        for sl in self.slices:
            x = sl(x)
            out.append(x / (self.torch.sqrt((x * x).sum(dim=1, keepdim=True)) + 1e-10))
        return out

    def __call__(self, a, b):
        """a, b: 같은 크기의 BGR uint8 이미지. 0에 가까울수록 지각적으로 비슷하다."""
        def prep(x):
            return self.torch.from_numpy(x[..., ::-1].copy()).float().div(127.5).sub(1).permute(2, 0, 1).unsqueeze(0)
        with self.torch.inference_mode():
            fa, fb = self._features(prep(a)), self._features(prep(b))
            val = sum(self.torch.nn.functional.conv2d((x - y) ** 2, w).mean() for x, y, w in zip(fa, fb, self.lins))
            return float(val)


# ---------- 무참조(NR) ----------

IQA_OPTIONS = {'input': '전체 이미지 한 장, RGB float32 0~1, NCHW', 'device': 'cpu', 'crop': '없음',
               'pretrained_model_path': 'assets iqa.<name>.weights(자동 다운로드 차단)'}


class IqaMetrics:
    """pyiqa NIQE/BRISQUE. status[name]={'available': bool, 'reason': str|None}."""

    def __init__(self, cfg):
        self.metrics, self.status, self.weights, self.pyiqa_version = {}, {}, {}, None
        cfg = cfg or {}
        for name in ('niqe', 'brisque'):
            w = (cfg.get(name) or {}).get('weights')
            self.weights[name] = w
        try:
            import pyiqa
            import torch
        except ImportError as e:
            for name in ('niqe', 'brisque'):
                self.status[name] = {'available': False, 'reason': f'pyiqa 미설치: {e}'}
            return
        try:
            import importlib.metadata as md
            self.pyiqa_version = md.version('pyiqa')
        except Exception:
            self.pyiqa_version = getattr(pyiqa, '__version__', None)
        self.torch = torch
        for name in ('niqe', 'brisque'):
            w = self.weights[name]
            if not w or not Path(w).is_file():
                self.status[name] = {'available': False,
                                     'reason': f'{name} weights 경로 미설정/없음(자동 다운로드 차단: assets iqa.{name}.weights 필요)'}
                continue
            try:
                self.metrics[name] = pyiqa.create_metric(name, device=torch.device('cpu'), pretrained_model_path=str(w))
                self.status[name] = {'available': True, 'reason': None}
            except Exception as e:
                self.status[name] = {'available': False, 'reason': f'{name} 초기화 실패: {type(e).__name__}: {e}'}

    def describe(self):
        """결과 JSON용: 지표별 사용 옵션, pyiqa 버전, weights 경로/sha256, 사용 가능 여부."""
        from .manifest import sha256_file
        return {name: {**self.status.get(name, {'available': False, 'reason': '초기화되지 않음'}),
                       'pyiqa_version': self.pyiqa_version, 'options': IQA_OPTIONS,
                       'weights_path': None if self.weights.get(name) is None else str(self.weights[name]),
                       'weights_sha256': None if not self.weights.get(name) else sha256_file(self.weights[name])}
                for name in ('niqe', 'brisque')}

    def score(self, bgr):
        """모든 변형에 같은 옵션: 전체 이미지, RGB float32 0~1, CPU. (값, 오류) 반환.

        값은 계산하지 못한 지표가 None이고, 실행 중 실패(작은 이미지, NaN 등)는 오류 dict에 지표별 사유로 남긴다.
        한 지표의 실패가 모델 프레임/탐지 결과를 버리게 하지 않는다. 초기화부터 불가능한 지표는 status에 사유가 있다.
        """
        out, errors = {'niqe': None, 'brisque': None}, {}
        if not self.metrics:
            return out, errors
        try:
            x = self.torch.from_numpy(bgr[..., ::-1].copy()).float().div(255).permute(2, 0, 1).unsqueeze(0)
        except Exception as e:
            return out, {name: f'입력 변환 실패: {type(e).__name__}: {e}' for name in self.metrics}
        for name, metric in self.metrics.items():
            try:
                with self.torch.inference_mode():
                    v = float(metric(x).item())
                if math.isfinite(v):
                    out[name] = v
                else:
                    errors[name] = f'{name} 결과가 유한하지 않음({v}): 이미지가 너무 작거나 통계 계산 불가'
            except Exception as e:
                errors[name] = f'{name} 계산 실패({bgr.shape[1]}x{bgr.shape[0]}): {type(e).__name__}: {e}'
        return out, errors


# ---------- 탐지 ----------

def load_gt(path):
    """GT common JSON {frames:[{frame_id, boxes:[{class_id, xyxy}]}]}(원본 픽셀 좌표)를 검증해 {frame_id: [(cls, xyxy)]}로 반환."""
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    frames = data.get('frames') if isinstance(data, dict) else None
    if not isinstance(frames, list):
        raise ValueError('GT JSON은 {"frames": [...]} 형태여야 합니다')
    out = {}
    for item in frames:
        fid = item.get('frame_id') if isinstance(item, dict) else None
        if isinstance(fid, bool) or not isinstance(fid, int) or fid < 0:
            raise ValueError(f'GT frame_id는 0 이상의 정수여야 합니다: {fid!r}')
        if fid in out:
            raise ValueError(f'GT frame_id 중복: {fid}')
        boxes = []
        for b in item.get('boxes', []):
            cid, xyxy = b.get('class_id'), b.get('xyxy')
            if isinstance(cid, bool) or not isinstance(cid, int) or cid < 0:
                raise ValueError(f'GT class_id는 0 이상의 정수여야 합니다: {cid!r}')
            if not isinstance(xyxy, list) or len(xyxy) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in xyxy):
                raise ValueError(f'GT xyxy는 유한한 숫자 4개여야 합니다: {xyxy!r}')
            if xyxy[2] < xyxy[0] or xyxy[3] < xyxy[1]:
                raise ValueError(f'GT xyxy 좌표 순서가 역전되었습니다: {xyxy}')
            boxes.append((cid, [float(v) for v in xyxy]))
        out[fid] = boxes
    return out


def normalize(xyxy, size):
    w, h = size
    return [xyxy[0] / w, xyxy[1] / h, xyxy[2] / w, xyxy[3] / h]


def iou(a, b):
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gt, preds, thr):
    """gt=[(cls, box)], preds=[(cls, conf, box)](정규화 좌표). conf 내림차순 탐욕 매칭 → 예측별 TP 여부 리스트(preds 순서)."""
    used, flags = set(), [False] * len(preds)
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i][1]):
        cls, _, box = preds[pi]
        best, best_iou = None, thr
        for gi, (gcls, gbox) in enumerate(gt):
            if gi in used or gcls != cls:
                continue
            v = iou(box, gbox)
            if v >= best_iou:
                best, best_iou = gi, v
        if best is not None:
            used.add(best)
            flags[pi] = True
    return flags


def prf(tp, fp, fn):
    """정의되지 않는 값(분모 0)은 None으로 둔다. F1=2tp/(2tp+fp+fn)이라 예측이 없고 GT만 있으면 recall 0, F1 0, precision 정의 안 됨."""
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': p, 'recall': r, 'f1': f1}


def frame_eval(gt, preds, thr=0.5):
    flags = match(gt, preds, thr)
    tp = sum(flags)
    return {**prf(tp, len(preds) - tp, len(gt) - tp), 'num_gt': len(gt), 'iou_threshold': thr}


def average_precision(gt_frames, pred_frames, cls, thr):
    """COCO식 101점 보간 AP. gt_frames/pred_frames는 평가 대상 프레임 리스트(같은 순서)."""
    n_gt = sum(1 for g in gt_frames for c, _ in g if c == cls)
    if n_gt == 0:
        return None
    scored = []
    for g, p in zip(gt_frames, pred_frames):
        g_cls = [x for x in g if x[0] == cls]
        p_cls = [x for x in p if x[0] == cls]
        scored += list(zip((x[1] for x in p_cls), match(g_cls, p_cls, thr)))
    scored.sort(key=lambda t: -t[0])
    tp_c = fp_c = 0
    recalls, precisions = [], []
    for _, hit in scored:
        tp_c, fp_c = tp_c + hit, fp_c + (not hit)
        recalls.append(tp_c / n_gt)
        precisions.append(tp_c / (tp_c + fp_c))
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    total = 0.0
    for k in range(101):
        r = k / 100
        j = next((i for i, rv in enumerate(recalls) if rv >= r), None)
        total += precisions[j] if j is not None else 0.0
    return total / 101


def evaluate_detection(gt_frames, pred_frames):
    """평가 대상 프레임 전체에 대해 micro P/R/F1(IoU .5)과 mAP50, AP50:95를 계산한다.

    예측은 conf>=고정 임계값만 남아 있으므로 표준 mAP(낮은 conf까지 곡선)보다 보수적으로 나온다.
    """
    tp = fp = fn = 0
    for g, p in zip(gt_frames, pred_frames):
        r = frame_eval(g, p)
        tp, fp, fn = tp + r['tp'], fp + r['fp'], fn + r['fn']
    classes = sorted({c for g in gt_frames for c, _ in g})
    result = {**prf(tp, fp, fn), 'n_eval_frames': len(gt_frames), 'map50': None, 'map50_95': None}
    if classes:
        per_thr = [[average_precision(gt_frames, pred_frames, c, t) for c in classes] for t in IOU_THRESHOLDS]
        result['map50'] = sum(per_thr[0]) / len(classes)
        result['map50_95'] = sum(sum(row) / len(classes) for row in per_thr) / len(IOU_THRESHOLDS)
    return result
