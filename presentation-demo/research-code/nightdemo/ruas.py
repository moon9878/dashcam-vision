"""RUAS(Liu et al., CVPR 2021) 공식 코드를 추론 전용으로 불러온다. 어떤 것도 다운로드하지 않는다.

assets 예: "ruas": {"source": ".../RUAS/model.py", "weights": ".../RUAS/ckpt/lol.pt",
                   "repo_dir": ".../RUAS", "checkpoint_variant": "lol"}

- 공식 model.py는 `from operations import *`, `import genotypes`처럼 절대 import를 쓴다. 로드하는 동안만
  repo_dir을 sys.path 맨 앞에 두고, 같은 이름의 기존 모듈은 잠시 빼 두었다가 끝나면 원래대로 되돌린다.
- 공식 Network.__init__은 학습 손실·SGD 옵티마이저를 만들고 상대 경로 './model/denoise.pt'를 읽는다.
  추론에는 필요 없고 작업 폴더에 따라 실패하므로 __init__만 다시 구성한 하위 클래스를 쓴다.
  forward는 공식 구현 그대로다. 손실 모듈에는 학습 파라미터가 없어(MSELoss/SmoothLoss/TVLoss) state_dict 키는
  enhance_net.*, denoise_net.*뿐이며 strict=True로 전체 키 일치를 확인한다.
- 출력: 공식 test.py와 같이 lol은 u_list[-1](denoise 후), upe/dark는 u_list[-2](denoise 전).
- 전처리: BGR uint8 → RGB float32 0~1 NCHW, 리사이즈/패딩 없음. 후처리: clamp(0,1) 후 기존 to_bgr(×255 round).
  공식 save_images는 astype('uint8')(내림)이라 같은 float 출력에서 최대 1LSB 차이가 날 수 있다.
"""
import contextlib
import hashlib
import importlib.util
import sys
from pathlib import Path

from .manifest import sha256_file
from .models import to_bgr, to_tensor

VARIANT_OUTPUT_INDEX = {'lol': -1, 'upe': -2, 'dark': -2}
VENDOR_MODULES = ('operations', 'genotypes')
PREPROCESSING = 'BGR uint8 → RGB float32 /255, NCHW(1x3xHxW), 리사이즈·패딩·정규화 없음, CPU'
POSTPROCESSING = ('clamp(0,1) → ×255 round → uint8 BGR(nightdemo.models.to_bgr, 다른 모델과 같은 양자화). '
                  '공식 test.py save_images는 내림(astype uint8)이라 최대 1LSB 차이 가능')


@contextlib.contextmanager
def vendor_import_path(repo_dir):
    """repo_dir을 import 경로 맨 앞에 잠시 둔다. 끝나면 sys.path와 operations/genotypes 모듈을 원래대로 되돌린다."""
    repo = str(Path(repo_dir).resolve())
    saved = {name: sys.modules.pop(name) for name in VENDOR_MODULES if name in sys.modules}
    sys.path.insert(0, repo)
    try:
        yield
    finally:
        try:
            sys.path.remove(repo)
        except ValueError:
            pass
        for name in VENDOR_MODULES:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def import_official_model(source, repo_dir):
    """공식 model.py를 고유 모듈 이름으로 불러온다. operations/genotypes가 repo_dir의 것인지 확인한다."""
    source, repo = Path(source).resolve(), Path(repo_dir).resolve()
    name = 'nightdemo_ruas_' + hashlib.sha1(str(source).encode()).hexdigest()[:10]
    with vendor_import_path(repo):
        spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    for attr in ('genotypes', 'EnhanceNetwork', 'DenoiseNetwork', 'Network', 'OPS'):
        if not hasattr(module, attr):
            raise ImportError(f'RUAS model.py에 {attr}가 없습니다: {source}')
    gfile = Path(module.genotypes.__file__).resolve()
    if gfile.parent != repo:
        raise ImportError(f'RUAS genotypes가 repo_dir 밖에서 로드됨: {gfile}')
    return module


def build_inference_network(module, torch):
    """공식 Network의 하위 클래스: forward는 그대로, __init__은 두 하위 망만 만든다(손실·옵티마이저·denoise.pt 로드 없음)."""
    nn = torch.nn

    class RuasInference(module.Network):
        def __init__(self):
            nn.Module.__init__(self)
            self.iem_nums, self.nrm_nums = 3, 3
            self.enhance_channel, self.denoise_channel = 3, 6
            self.enhance_net = module.EnhanceNetwork(iteratioin=self.iem_nums, channel=self.enhance_channel,
                                                     genotype=module.genotypes.IEM)
            self.denoise_net = module.DenoiseNetwork(layers=self.nrm_nums, channel=self.denoise_channel,
                                                     genotype=module.genotypes.NRM)
    return RuasInference()


def load_checkpoint(torch, path):
    """weights_only CPU 로드. 전체가 'module.' 접두어면 벗긴다. 텐서 dict가 아니면 거부."""
    obj = torch.load(str(path), map_location='cpu', weights_only=True)
    if not isinstance(obj, dict) or not obj or not all(torch.is_tensor(v) for v in obj.values()):
        raise ValueError(f'RUAS 체크포인트가 텐서 state_dict가 아닙니다: {path}')
    if all(k.startswith('module.') for k in obj):
        obj = {k[len('module.'):]: v for k, v in obj.items()}
    return obj


def git_head(repo_dir):
    """.git 파일을 직접 읽어 HEAD commit을 돌려준다(git 실행 없음). 알 수 없으면 None."""
    git = Path(repo_dir) / '.git'
    try:
        head = (git / 'HEAD').read_text().strip()
        if not head.startswith('ref: '):
            return head or None
        ref = head[5:]
        if (git / ref).is_file():
            return (git / ref).read_text().strip() or None
        for line in (git / 'packed-refs').read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref:
                return parts[0]
    except OSError:
        pass
    return None


class RuasEnhancer:
    """BGR uint8 한 장 → BGR uint8 한 장(같은 크기). CPU FP32, 프레임 독립."""

    kind = 'ruas'

    def __init__(self, torch, net, variant, info):
        self.torch, self.net, self.variant, self.info = torch, net.eval(), variant, info
        self.output_index = VARIANT_OUTPUT_INDEX[variant]

    def __call__(self, bgr):
        import numpy as np
        if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError('RUAS 입력은 HxWx3 BGR uint8이어야 합니다')
        torch = self.torch
        x = to_tensor(torch, bgr)
        with torch.inference_mode():
            u_list, _ = self.net(x)
            out = u_list[self.output_index]
            if out.shape != x.shape:
                raise RuntimeError(f'RUAS 출력 shape {tuple(out.shape)}가 입력 {tuple(x.shape)}과 다릅니다')
            if not bool(torch.isfinite(out).all()):
                raise RuntimeError('RUAS 출력에 NaN/Inf가 있습니다')
            out = out.clamp(0, 1)
        return to_bgr(out)


def load_ruas(sec, torch=None):
    """assets['ruas'] 섹션으로 RuasEnhancer를 만든다. 실패는 예외로 알린다(호출 쪽이 모델별로 기록)."""
    if not isinstance(sec, dict):
        raise ValueError('assets config에 "ruas" 섹션이 없습니다')
    for k in ('source', 'weights'):
        if not sec.get(k):
            raise ValueError(f'assets config "ruas.{k}"가 없습니다')
        if not Path(sec[k]).is_file():
            raise FileNotFoundError(f'ruas.{k} 파일이 없습니다(자동 다운로드하지 않음): {sec[k]}')
    variant = sec.get('checkpoint_variant')
    if variant not in VARIANT_OUTPUT_INDEX:
        raise ValueError(f'ruas.checkpoint_variant는 {sorted(VARIANT_OUTPUT_INDEX)} 중 하나여야 합니다: {variant!r}')
    stem = Path(sec['weights']).stem
    if stem in VARIANT_OUTPUT_INDEX and stem != variant:
        raise ValueError(f'ruas.weights({stem}.pt)와 checkpoint_variant({variant})가 다릅니다: 출력 index가 달라짐')
    repo = Path(sec.get('repo_dir') or Path(sec['source']).parent).resolve()
    if torch is None:
        import torch
    module = import_official_model(sec['source'], repo)
    net = build_inference_network(module, torch)
    state = load_checkpoint(torch, sec['weights'])
    net.load_state_dict(state, strict=True)
    net = net.float().to('cpu').eval()
    for p in net.parameters():
        p.requires_grad_(False)
    info = {
        'device': 'cpu', 'precision': 'float32', 'checkpoint_variant': variant,
        'output_index': VARIANT_OUTPUT_INDEX[variant],
        'output_rule': '공식 test.py: lol → u_list[-1](denoise 후), upe/dark → u_list[-2]',
        'weights_path': str(sec['weights']), 'weights_sha256': sha256_file(sec['weights']),
        'source_path': str(sec['source']), 'source_sha256': sha256_file(sec['source']),
        'operations_sha256': sha256_file(repo / 'operations.py'), 'genotypes_sha256': sha256_file(repo / 'genotypes.py'),
        'repo_dir': str(repo), 'repo_commit': git_head(repo),
        'state_dict_keys': len(state), 'state_dict_prefixes': sorted({k.split('.', 1)[0] for k in state}),
        'load_strict': True, 'weights_only': True,
        'init': '공식 Network 하위 클래스: nn.Module.__init__ + EnhanceNetwork(3,3,IEM) + DenoiseNetwork(3,6,NRM); '
                '학습 손실/옵티마이저/./model/denoise.pt 로드 생략, forward 공식 그대로',
        'preprocessing': PREPROCESSING, 'postprocessing': POSTPROCESSING,
    }
    return RuasEnhancer(torch, net, variant, info)
