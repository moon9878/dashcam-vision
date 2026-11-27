#!/usr/bin/env python3
"""발표용 재생 패키지(vision-demo) 생성기. Python 3.10+ 표준 라이브러리만 쓰고 모델·추론·다운로드는 하지 않는다.

입력(--source 실험 root, --app 현재 앱 root, 이 폴더)은 읽기만 한다. --output은 새 폴더, --zip은 새 파일이어야 한다.
결과 JSON/JSONL/CSV/HTML/MD 안의 개인 로컬 절대 경로는 [LOCAL_PATH_OMITTED]로 가리고(그 외 내용·URL·상대 경로는 그대로),
가린 파일 때문에 바뀐 탐지 요약의 원시 기록 해시만 다시 계산해 PACKAGE_MANIFEST.json에 원래 값과 함께 기록한다.

예: python build_package.py --source <실험 root> --app <저장소 root> --output <새 폴더> --zip <새 파일.zip>
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT_NAME = 'vision-demo'
MARKER = '[LOCAL_PATH_OMITTED]'
CHUNK = 1024 * 1024
ZIP_LIMIT = 2 * 1024 ** 3
# 개인 로컬 절대 경로: macOS/Linux 사용자 홈(WSL 포함)과 Windows 드라이브 경로. URL 안(앞이 문자·점·콜론)과 상대 경로는 제외
_STOP = r'\s"\'<>,;|)\]}`'
PATH_RE = re.compile(rf'(?<![\w.:-])(?:/mnt/[A-Za-z])?/(?:Users|home)/[^/{_STOP}]+[^{_STOP}]*'
                     rf'|(?<![\w])[A-Za-z]:[\\/][^{_STOP}]*')
SANITIZE_TYPES = {'.json', '.jsonl', '.csv', '.html', '.md'}
SCAN_TYPES = SANITIZE_TYPES | {'.py', '.js', '.txt', '.bat', '.command', '.sh'}
MEDIA_TYPES = {'.mp4', '.png'}
EXEC_FILES = {'start_macos.command', 'start_linux.sh'}
SHARED_REQUIRED = ('serve.py', 'start_windows.bat', 'start_macos.command', 'start_linux.sh')
SHARED_OPTIONAL = ('build_package.py', 'README.md')
WEB_FILES = ('index.html', 'trends.js', 'unified.js')
# 실험 root의 지지 파일(experiment.ROOT_FILES 중 원본 검증 2개는 original_validation/으로 옮겨 현재 패키지 검증과 구분)
ROOT_COPY = ('README.md', 'TEAM_INPUT.md', 'provenance.json', 'FINAL_STATUS.json', 'ruas_verification.json', 'input_verification.json')
ORIGINAL_VALIDATION = ('verification.json', 'browser_verification.json')
SKIP_DIRS = {'backups', 'source_snapshot', '__pycache__'}
REQUIRED_RESULTS = ('summary.json', 'inputs_manifest.json', 'frames.jsonl', 'report.html', 'detection/summary.json', 'detection/frames.jsonl')
DATA = 'data/experiment'
DEFAULT_EXPECT = {'videos': 588, 'quality_rows': 10080, 'detection_rows': 10920, 'root_csv': 4}
REPORT_NOTICE = ('<div style="border:2px solid #b45309;background:#fffbeb;color:#111;padding:10px 14px;margin:0 0 12px;font:14px/1.5 sans-serif">'
                 '<b>공유용 재생 패키지 안내</b> — 이 보고서는 원본 실험 결과의 사본이며 패키징 때 화질 지표·모델·YOLO를 다시 실행하지 않았습니다. '
                 'YOLO 탐지 수와 confidence는 정답 라벨(GT)이 없는 기록이라 정확도(precision/recall/mAP)가 아니며, '
                 '기존 대비 &quot;정확도 향상&quot;으로 해석할 수 없습니다. 개인 로컬 경로는 ' + MARKER + '로 가렸습니다.</div>')


class BuildError(Exception):
    pass


# ---------- 개인 경로 가리기 ----------
def sanitize_text(text):
    """→ (가린 문자열, 치환 수)."""
    return PATH_RE.subn(MARKER, text)


def _walk(value):
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, list):
        out, n = [], 0
        for v in value:
            v, k = _walk(v)
            out.append(v)
            n += k
        return out, n
    if isinstance(value, dict):
        out, n = {}, 0
        for key, v in value.items():
            key, k1 = sanitize_text(key)
            v, k2 = _walk(v)
            out[key] = v
            n += k1 + k2
        return out, n
    return value, 0


def _dump(data, multiline):
    # allow_nan: 원본의 NaN/Infinity 기록을 그대로 유지(replay helper가 null로 읽음)
    return json.dumps(data, ensure_ascii=False, indent=2 if multiline else None)


def sanitize_bytes(raw, suffix):
    """파일 내용 → (새 bytes 또는 None(바꿀 것 없음 → 원본 bytes 유지), 치환 수). JSON은 파싱 후 문자열 값·키만 바꾼다."""
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        raise BuildError('UTF-8 텍스트가 아닙니다') from None
    bom = '﻿' if text.startswith('﻿') else ''
    body = text[len(bom):]
    if suffix == '.json':
        try:
            data, n = _walk(json.loads(body))
        except ValueError:
            raise BuildError('JSON을 읽을 수 없습니다') from None
        if not n:
            return None, 0
        tail = '\n' if body.endswith('\n') else ''
        return (bom + _dump(data, '\n' in body.strip()) + tail).encode('utf-8'), n
    if suffix == '.jsonl':
        lines, total = body.splitlines(keepends=True), 0
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                data, n = _walk(json.loads(line))
            except ValueError:
                raise BuildError(f'JSONL {i + 1}행을 읽을 수 없습니다') from None
            if n:
                ending = line[len(line.rstrip('\r\n')):]
                lines[i], total = _dump(data, False) + ending, total + n
        return ((bom + ''.join(lines)).encode('utf-8'), total) if total else (None, 0)
    new, n = sanitize_text(body)
    return ((bom + new).encode('utf-8'), n) if n else (None, 0)


def find_personal_paths(raw, suffix):
    """최종 검사: 남은 개인 경로가 있으면 True. JSON은 escape(\\uXXXX·\\/)까지 풀어서 본다."""
    text = raw.decode('utf-8', errors='replace')
    if PATH_RE.search(text):
        return True
    if suffix in ('.json', '.jsonl'):
        docs = [text] if suffix == '.json' else [line for line in text.splitlines() if line.strip()]
        for doc in docs:
            try:
                if _walk(json.loads(doc.lstrip('﻿')))[1]:
                    return True
            except ValueError:
                return True
    return False


# ---------- 파일 유틸 ----------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(CHUNK), b''):
            h.update(block)
    return h.hexdigest()


def _overlaps(a, b):
    return a == b or a in b.parents or b in a.parents


def _hidden_or_backup(name):
    return name.startswith('.') or '.bak-' in name or name in SKIP_DIRS


class Builder:
    def __init__(self, source, app, output, zip_path=None, expect=None, project=HERE):
        self.source, self.app, self.project = Path(source).resolve(), Path(app).resolve(), Path(project).resolve()
        self.output = Path(output).expanduser().resolve()
        self.zip_path = Path(zip_path).expanduser().resolve() if zip_path else None
        self.expect = {**DEFAULT_EXPECT, **(expect or {})}
        self.data = self.output / DATA
        self.sanitized, self.modified, self.excluded = [], [], []
        self.omitted = Counter()
        self.counts, self.regenerated, self.created = {}, [], False

    # ----- 입력 검사 -----
    def check_inputs(self):
        if not (self.source / 'results').is_dir():
            raise BuildError(f'--source에 results/ 폴더가 없습니다: {self.source}')
        for rel in REQUIRED_RESULTS:
            p = self.source / 'results' / rel
            if p.is_symlink() or not p.is_file():
                raise BuildError(f'필수 결과 파일이 없습니다: results/{rel}')
        for rel in ['nightdemo/experiment.py', *(f'nightdemo/web/{n}' for n in WEB_FILES)]:
            if not (self.app / rel).is_file():
                raise BuildError(f'--app에 필수 파일이 없습니다: {rel}')
        for name in SHARED_REQUIRED:
            if not (self.project / name).is_file():
                raise BuildError(f'공유 프로젝트 파일이 없습니다: {name}')
        if self.output.exists():
            raise BuildError(f'--output이 이미 있습니다(덮어쓰지 않음): {self.output}')
        for label, inp in (('--source', self.source), ('--app', self.app), ('presentation-demo', self.project)):
            if _overlaps(self.output, inp):
                raise BuildError(f'--output이 입력({label})과 겹칩니다. 입력 밖의 새 폴더를 지정하세요')
        if self.zip_path:
            if self.zip_path.suffix.lower() != '.zip':
                raise BuildError('--zip은 .zip 파일 경로여야 합니다')
            partial = self.zip_path.with_name(self.zip_path.name + '.partial')
            if self.zip_path.exists() or partial.exists():
                raise BuildError(f'--zip 파일(또는 .partial)이 이미 있습니다(덮어쓰지 않음): {self.zip_path}')
            for inp in (self.source, self.app, self.project, self.output):
                if _overlaps(self.zip_path, inp):
                    raise BuildError('--zip 경로가 입력 폴더나 --output 안에 있습니다. 다른 위치를 지정하세요')

    # ----- 복사 -----
    def copy(self, src, rel, sanitize=False, exec_bit=False, newline=None):
        """src → output/rel. sanitize면 개인 경로를 가리고 가리기 전 원본 해시를 기록한다. newline은 줄바꿈 정규화(launcher)."""
        dst = self.output / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        suffix = Path(rel).suffix.lower()
        if newline is not None:
            text = src.read_bytes().replace(b'\r\n', b'\n')
            dst.write_bytes(text.replace(b'\n', newline) if newline != b'\n' else text)
        elif sanitize and suffix in SANITIZE_TYPES:
            raw = src.read_bytes()
            try:
                new, n = sanitize_bytes(raw, suffix)
            except BuildError as e:
                raise BuildError(f'{rel}: {e}') from None
            dst.write_bytes(raw if new is None else new)
            if new is not None:   # 패키지 쪽 최종 해시는 files 목록에 있다
                self.sanitized.append({'path': rel, 'source_sha256': hashlib.sha256(raw).hexdigest(), 'replacements': n})
        else:
            shutil.copyfile(src, dst)
        if exec_bit:
            os.chmod(dst, 0o755)
        return dst

    def copy_project(self):
        for name in SHARED_REQUIRED + SHARED_OPTIONAL:
            src = self.project / name
            if not src.is_file():
                continue
            nl = b'\r\n' if name.endswith('.bat') else b'\n' if name in EXEC_FILES else None
            self.copy(src, name, exec_bit=name in EXEC_FILES, newline=nl)
        for sub, pattern in (('docs', '*'), ('tests', '*.py')):
            base = self.project / sub
            if not base.is_dir():
                continue
            for p in sorted(base.rglob(pattern)):
                rel = p.relative_to(self.project)
                if p.is_file() and not p.is_symlink() and not any(_hidden_or_backup(x) for x in rel.parts):
                    self.copy(p, rel.as_posix())

    def copy_app(self):
        (self.output / 'replay').mkdir(parents=True)
        (self.output / 'replay' / '__init__.py').write_bytes(b'')
        self.copy(self.app / 'nightdemo' / 'experiment.py', 'replay/experiment.py')
        for name in WEB_FILES:
            self.copy(self.app / 'nightdemo' / 'web' / name, f'web/{name}')
        # 원본 실험 코드(참고용). 하위 폴더(.venv·가중치·runtime)는 보지 않고 최상위 .py만 복사한다
        for sub in ('nightdemo', 'scripts'):
            base = self.app / sub
            if not base.is_dir():
                continue
            for p in sorted(base.glob('*.py')):
                rel = f'research-code/{sub}/{p.name}'
                if p.is_symlink() or not p.is_file() or _hidden_or_backup(p.name):
                    continue
                if PATH_RE.search(p.read_text(encoding='utf-8', errors='replace')):
                    self.excluded.append({'path': rel, 'reason': '개인 로컬 절대 경로가 들어 있어 제외'})
                    continue
                self.copy(p, rel)

    def copy_results(self):
        res = self.source / 'results'
        root_csv = 0
        for dirpath, dirnames, filenames in os.walk(res):   # followlinks=False: 심볼릭 링크 폴더는 들어가지 않음
            here = Path(dirpath)
            rel_dir = here.relative_to(res)
            for d in list(dirnames):
                if _hidden_or_backup(d) or (here / d).is_symlink():
                    dirnames.remove(d)
                    self.omitted['excluded_dirs'] += 1
            for name in sorted(filenames):
                p, suffix = here / name, Path(name).suffix.lower()
                rel = (rel_dir / name).as_posix()
                if _hidden_or_backup(name):
                    continue
                if p.is_symlink():
                    self.excluded.append({'path': f'results/{rel}', 'reason': '심볼릭 링크는 포함하지 않음'})
                    continue
                at_root = rel_dir == Path('.')
                if suffix == '.png':
                    if not name.startswith('mosaic'):
                        self.omitted['frame_png'] += 1
                        self.omitted['frame_png_bytes'] += p.stat().st_size
                        continue
                elif suffix == '.html':
                    if not at_root:
                        self.omitted['other_files'] += 1
                        continue
                elif suffix not in ('.json', '.jsonl', '.csv', '.mp4'):
                    self.omitted['other_files'] += 1
                    continue
                root_csv += at_root and suffix == '.csv'
                self.copy(p, f'{DATA}/results/{rel}', sanitize=True)
        self.counts['root_csv'] = root_csv
        for name in ROOT_COPY:
            p = self.source / name
            if p.is_file() and not p.is_symlink():
                self.copy(p, f'{DATA}/{name}', sanitize=True)
        for name in ORIGINAL_VALIDATION:
            p = self.source / name
            if p.is_file() and not p.is_symlink():
                self.copy(p, f'{DATA}/original_validation/{name}', sanitize=True)

    # ----- 정합성 -----
    def _rows(self, path):
        per, bad = Counter(), 0
        with open(path, encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if not isinstance(rec, dict) or not isinstance(rec.get('clip_id'), str) or not isinstance(rec.get('method'), str):
                    bad += 1
                    continue
                per[(rec['clip_id'], rec['method'])] += 1
        return per, bad

    def _check_rows(self, label, path, clips):
        per, bad = self._rows(path)
        if bad:
            raise BuildError(f'{label}: 읽을 수 없는 행 {bad}개')
        unknown = sorted({c for c, _ in per} - set(clips))
        if unknown:
            raise BuildError(f'{label}: 입력 manifest에 없는 clip {unknown[:5]}')
        methods = {}
        for (clip, method), n in per.items():
            methods.setdefault(clip, set()).add(method)
            if n != clips[clip]:
                raise BuildError(f'{label}: {clip}/{method} 행 {n}개(frame_count {clips[clip]}개와 다름)')
        sets = {frozenset(methods.get(c, ())) for c in clips}
        if len(sets) != 1 or not next(iter(sets)):
            raise BuildError(f'{label}: clip마다 방식 목록이 다르거나 비어 있습니다')
        return sum(per.values()), len(next(iter(sets)))

    def verify_results(self):
        res = self.data / 'results'
        manifest = json.loads((res / 'inputs_manifest.json').read_text(encoding='utf-8'))
        src_manifest = json.loads((self.source / 'results' / 'inputs_manifest.json').read_text(encoding='utf-8'))
        clips = {}
        for c in manifest.get('clips') or []:
            n = c.get('frame_count') if isinstance(c, dict) else None
            if not isinstance(c, dict) or not isinstance(c.get('id'), str) or isinstance(n, bool) or not isinstance(n, int) or n <= 0:
                raise BuildError('inputs_manifest.json의 clip 항목(id/frame_count)이 올바르지 않습니다')
            clips[c['id']] = n
        if not clips:
            raise BuildError('inputs_manifest.json에 clip이 없습니다')
        # 데이터 출처·라이선스(CC BY-NC 4.0 등) 표기는 가리기 전후 같아야 한다
        keep = ('source', 'license', 'title')
        if [{k: c.get(k) for k in keep} for c in manifest['clips']] != [{k: c.get(k) for k in keep} for c in src_manifest.get('clips') or []]:
            raise BuildError('inputs_manifest.json의 출처/라이선스 표기가 경로 가리기 중 바뀌었습니다')
        q_rows, q_methods = self._check_rows('results/frames.jsonl', res / 'frames.jsonl', clips)
        d_rows, d_methods = self._check_rows('results/detection/frames.jsonl', res / 'detection' / 'frames.jsonl', clips)
        videos = sum(1 for p in res.rglob('*.mp4'))
        det = json.loads((res / 'detection' / 'summary.json').read_text(encoding='utf-8'))
        det_clips = det.get('clips') if isinstance(det.get('clips'), dict) else {}
        missing = []
        for clip, info in det_clips.items():
            comparisons = info.get('comparisons') if isinstance(info, dict) and isinstance(info.get('comparisons'), dict) else {}
            for name in comparisons:   # 화면이 YOLO 박스 ON/OFF로 재생하는 두 MP4
                for rel in (f'{clip}/{name}', f'detection/{clip}/{name}'):
                    if not (res / rel).is_file():
                        missing.append(rel)
        for clip in clips:
            if not any((res / clip).glob('*.mp4')):
                missing.append(f'{clip}/*.mp4')
        if missing:
            raise BuildError(f'MP4가 없습니다: {", ".join(missing[:10])}' + (f' 외 {len(missing) - 10}개' if len(missing) > 10 else ''))
        self.counts.update(clips=len(clips), quality_rows=q_rows, quality_methods=q_methods, detection_rows=d_rows,
                           detection_methods=d_methods, videos=videos, mosaic_png=sum(1 for _ in res.rglob('mosaic*.png')))
        wrong = [f'{k} {self.counts[k]}(기대 {v})' for k, v in self.expect.items() if v is not None and self.counts.get(k) != v]
        if wrong:
            raise BuildError('결과 수가 기대와 다릅니다: ' + ', '.join(wrong))

    def regenerate_detection_hashes(self):
        """원본에서 탐지 요약 해시가 원시 기록과 일치했는지 확인한 뒤, 가린 패키지 파일 기준으로 다시 계산한다."""
        det_path = self.data / 'results' / 'detection' / 'summary.json'
        raw = det_path.read_text(encoding='utf-8')
        det = json.loads(raw)
        regenerated = []
        for field, rel in (('source_frames_sha256', 'frames.jsonl'), ('source_manifest_sha256', 'inputs_manifest.json')):
            original = sha256_file(self.source / 'results' / rel)
            if det.get(field) != original:
                raise BuildError(f'원본 탐지 요약의 {field}가 원본 results/{rel}과 다릅니다(원본 탐지 결과가 이미 오래됨). 패키지를 만들지 않습니다')
            package = sha256_file(self.data / 'results' / rel)
            if package != original:
                det[field] = package
                regenerated.append({'file': f'{DATA}/results/detection/summary.json', 'field': field, 'covers': f'{DATA}/results/{rel}',
                                    'original': original, 'package': package})
        if regenerated:
            det_path.write_text(_dump(det, '\n' in raw.strip()) + ('\n' if raw.endswith('\n') else ''), encoding='utf-8')
            self.modified.append({'path': f'{DATA}/results/detection/summary.json', 'change': '원시 기록 해시를 경로 가린 패키지 파일 기준으로 재계산'})
        self.regenerated = regenerated

    def mark_report(self):
        path = self.data / 'results' / 'report.html'
        html = path.read_text(encoding='utf-8')
        new, n = re.subn(r'(<body\b[^>]*>)', lambda m: m.group(1) + REPORT_NOTICE, html, count=1, flags=re.I)
        path.write_text(new if n else REPORT_NOTICE + html, encoding='utf-8')
        self.modified.append({'path': f'{DATA}/results/report.html', 'change': '재생본·GT 없음(정확도 아님) 안내 문단 추가'})

    def check_replay(self):
        """패키지에 들어간 replay helper로 API를 실제로 만들어 본다(서버·추론 없이 파일만 읽음)."""
        spec = importlib.util.spec_from_file_location('vision_demo_build_check', self.output / 'replay' / 'experiment.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / mod.CONFIG_NAME).write_text(json.dumps({'root': str(self.data)}), encoding='utf-8')
            manifest = Path(tmp) / 'manifest_demo.json'
            payload = mod.api_payload(manifest)
            if payload.get('available') is not True:
                raise BuildError(f'패키지 데이터로 /api/experiment를 만들 수 없습니다: {payload.get("reason")}')
            if (payload.get('detection') or {}).get('available') is not True:
                raise BuildError(f'패키지 데이터의 탐지 결과를 쓸 수 없습니다: {payload["detection"].get("reason")}')
            first = payload['manifest']['clips'][0]['id']
            frames = mod.frame_series(manifest, first)
            if frames.get('available') is not True:
                raise BuildError(f'패키지 데이터로 프레임 추이를 만들 수 없습니다: {frames.get("reason")}')

    def write_verification(self):
        required = [*SHARED_REQUIRED, 'replay/__init__.py', 'replay/experiment.py', *(f'web/{n}' for n in WEB_FILES),
                    *(f'{DATA}/results/{r}' for r in REQUIRED_RESULTS)]
        missing = [r for r in required if not (self.output / r).is_file()]
        if missing:
            raise BuildError(f'패키지 기본 구성 파일이 없습니다: {missing}')
        c = self.counts
        v = {'mode': 'replay', 'status': 'pass', 'generated_at': self.generated_at,
             'original_png_included': False, 'results_remeasured': False, 'models_rerun': False,
             'source_quality_records': c['quality_rows'], 'detection_records': c['detection_rows'], 'videos': c['videos'],
             'clips': c['clips'], 'quality_methods': c['quality_methods'], 'detection_methods': c['detection_methods'],
             'mosaic_png': c['mosaic_png'], 'omitted_frame_png': self.omitted['frame_png'],
             'package_structure_ok': True, 'replay_api_ok': True, 'local_paths_sanitized_files': len(self.sanitized),
             'note': '공유용 재생 패키지의 구성 검증입니다. 원본 실험 검증 기록은 original_validation/에 그대로 보존했습니다.'}
        (self.data / 'verification.json').write_text(json.dumps(v, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        self.modified.append({'path': f'{DATA}/verification.json', 'change': '현재 패키지 검증으로 새로 작성(원본은 original_validation/)'})

    def scan_personal_paths(self):
        found = []
        for p in sorted(self.output.rglob('*')):
            if p.is_file() and p.suffix.lower() in SCAN_TYPES and find_personal_paths(p.read_bytes(), p.suffix.lower()):
                found.append(p.relative_to(self.output).as_posix())
        if found:
            raise BuildError(f'개인 로컬 절대 경로가 남은 파일: {found[:10]}')

    def write_manifest(self):
        files = []
        for p in sorted(self.output.rglob('*')):
            if p.is_symlink():
                raise BuildError(f'패키지에 심볼릭 링크가 있습니다: {p.relative_to(self.output)}')
            if p.is_file():
                rel = p.relative_to(self.output).as_posix()
                files.append({'path': rel, 'size': p.stat().st_size, 'sha256': sha256_file(p)})
        manifest = {
            'name': ROOT_NAME, 'manifest_version': 1, 'generated_at': self.generated_at, 'mode': 'replay',
            'runtime': 'Python 3.10+ 표준 라이브러리만(pip 설치·GPU·PyTorch·OpenCV·모델 가중치 불필요)',
            'original_png_included': False, 'results_remeasured': False, 'models_rerun': False, 'iqa_rerun': False,
            'notes': [
                '저장된 원본 실험 결과의 재생본입니다. 패키징 때 화질 지표·모델·YOLO를 다시 실행하지 않았습니다.',
                '개별 평가 프레임 PNG는 용량 때문에 제외했습니다(mosaic*.png만 포함). 저장된 PSNR/SSIM/LPIPS 등은 원본 실행에서 박스 없는 PNG로 계산한 값입니다.',
                'YOLO 탐지 수·confidence는 정답 라벨(GT) 없는 기록이며 정확도가 아닙니다.',
                f'개인 로컬 절대 경로는 {MARKER}로 가렸습니다. sanitized_files에 가리기 전 원본 SHA256을, files에 패키지 SHA256을 기록했습니다.',
                'run_metadata 등에 기록된 코드·입력 해시는 원본 실행 당시의 역사 자료이며 research-code/ 파일이나 가린 패키지 파일 해시와 다를 수 있습니다.',
                'research-code/는 원본 실험 코드 참고용입니다. 재추론에는 원본 입력·가중치·별도 Python 환경이 필요하며 이 패키지는 아무것도 다운로드하지 않습니다.',
                'files에는 PACKAGE_MANIFEST.json 자신은 포함하지 않습니다.'],
            'counts': self.counts, 'omitted': dict(self.omitted), 'sanitized_files': self.sanitized,
            'regenerated_hashes': self.regenerated, 'modified_files': self.modified,
            'original_validation': [f'{DATA}/original_validation/{n}' for n in ORIGINAL_VALIDATION
                                    if (self.data / 'original_validation' / n).is_file()],
            'excluded': self.excluded, 'files': files}
        (self.output / 'PACKAGE_MANIFEST.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        return manifest

    def write_zip(self, manifest):
        stored = sum(f['size'] for f in manifest['files'] if Path(f['path']).suffix.lower() in MEDIA_TYPES)
        if stored > ZIP_LIMIT:
            raise BuildError(f'미디어만 {stored} bytes라 ZIP 2 GiB 제한을 넘습니다')
        names = sorted([f['path'] for f in manifest['files']] + ['PACKAGE_MANIFEST.json'])
        partial = self.zip_path.with_name(self.zip_path.name + '.partial')
        self.zip_path.parent.mkdir(parents=True, exist_ok=True)
        z = zipfile.ZipFile(partial, 'x', allowZip64=True)   # 'x': 이미 있으면 실패(남의 파일을 지우지 않게 try 밖에서 연다)
        try:
            with z:
                for rel in names:
                    p = self.output / rel
                    st = p.stat()
                    # ZIP 시각은 1980년 이후만 가능(시간대 차이를 고려해 1980-01-02 이후로 맞춤)
                    info = zipfile.ZipInfo(f'{ROOT_NAME}/{rel}', date_time=time.localtime(max(st.st_mtime, 315619200))[:6])
                    info.create_system = 3   # Unix 권한(external_attr)을 해제 도구가 따르게
                    info.external_attr = (stat.S_IFREG | (0o755 if rel in EXEC_FILES else 0o644)) << 16
                    info.compress_type = zipfile.ZIP_STORED if p.suffix.lower() in MEDIA_TYPES else zipfile.ZIP_DEFLATED
                    info.file_size = st.st_size
                    with open(p, 'rb') as src, z.open(info, 'w') as dst:
                        shutil.copyfileobj(src, dst, CHUNK)
            size = partial.stat().st_size
            if size > ZIP_LIMIT:
                raise BuildError(f'ZIP이 {size} bytes로 2 GiB를 넘습니다')
            with zipfile.ZipFile(partial) as z:
                if sorted(z.namelist()) != [f'{ROOT_NAME}/{n}' for n in names]:
                    raise BuildError('ZIP 항목 목록이 패키지 파일과 다릅니다')
            partial.rename(self.zip_path)
        except BaseException:
            partial.unlink(missing_ok=True)   # 이번 실행이 만든 미완성 파일만 지운다
            raise
        return size

    def run(self):
        self.check_inputs()
        self.generated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        self.output.mkdir(parents=True)
        self.created = True
        self.copy_project()
        self.copy_app()
        self.copy_results()
        self.verify_results()
        self.regenerate_detection_hashes()
        self.mark_report()
        self.check_replay()
        self.write_verification()
        self.scan_personal_paths()
        manifest = self.write_manifest()
        zip_size = self.write_zip(manifest) if self.zip_path else None
        return manifest, zip_size


def main(argv=None):
    p = argparse.ArgumentParser(description='발표용 재생 패키지(vision-demo) 생성 — 입력은 읽기만 함')
    p.add_argument('--source', required=True, help='실험 root(results/ 포함)')
    p.add_argument('--app', required=True, help='현재 앱 root(nightdemo/, scripts/ 포함)')
    p.add_argument('--output', required=True, help='새로 만들 패키지 폴더(이미 있으면 거부)')
    p.add_argument('--zip', help='새로 만들 ZIP 파일(선택, 이미 있으면 거부)')
    for key, value in DEFAULT_EXPECT.items():
        p.add_argument(f'--expect-{key.replace("_", "-")}', type=int, default=value, help=f'기대 {key} 수(기본 {value})')
    args = p.parse_args(argv)
    expect = {k: getattr(args, f'expect_{k}') for k in DEFAULT_EXPECT}
    builder = Builder(args.source, args.app, args.output, args.zip, expect)
    try:
        manifest, zip_size = builder.run()
    except (BuildError, OSError) as e:
        print(f'패키지 생성 실패: {e}', file=sys.stderr)
        if builder.created:   # 이번 실행이 만든 폴더만 안내(자동 삭제하지 않음)
            print(f'미완성 패키지 폴더가 남았습니다(확인 후 직접 삭제): {builder.output}', file=sys.stderr)
        return 1
    c = manifest['counts']
    print(f'패키지 생성 완료: {builder.output} (파일 {len(manifest["files"]) + 1}개, MP4 {c["videos"]}, '
          f'화질 기록 {c["quality_rows"]}, 탐지 기록 {c["detection_rows"]}, 경로 가린 파일 {len(manifest["sanitized_files"])})')
    if zip_size is not None:
        print(f'ZIP: {builder.zip_path} ({zip_size / 1024 ** 3:.2f} GiB)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
