#!/usr/bin/env python3
"""발표용 재생 서버: 저장된 실험 결과를 127.0.0.1에서 읽기 전용으로 보여 준다(Python 3.10+ 표준 라이브러리만).

추론·모델·GPU·패키지 설치가 필요 없다. 실험 API와 파일 검사는 replay/experiment.py(원본 nightdemo/experiment.py 사본)를 그대로 쓴다.
데이터 폴더의 JSON은 바꾸지 않고, helper가 읽는 설정(manifest_demo.json·experiment.json)은 실행 중에만 임시 폴더에 만든다.
"""
import sys

if sys.version_info < (3, 10):
    sys.stderr.write('Python 3.10 이상이 필요합니다(현재 %d.%d). https://www.python.org/downloads/ 에서 설치하세요.\n' % sys.version_info[:2])
    sys.exit(2)

import argparse
import errno
import hashlib
import importlib.util
import json
import os
import socket
import socketserver
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
HOST = '127.0.0.1'
DEFAULT_PORT = 8765
ALLOWED_HOSTS = ('127.0.0.1', 'localhost', '::1')
HTML, JS = 'text/html; charset=utf-8', 'text/javascript; charset=utf-8'
WEB = {'/': ('index.html', HTML), '/index.html': ('index.html', HTML), '/trends.js': ('trends.js', JS), '/unified.js': ('unified.js', JS)}
# index.html 부트가 호출하는 기존 API의 빈 응답(재생 전용이라 캐시 영상·튜닝·작업 기능은 없다)
BOOT = {'/api/tuning': {}, '/api/scenes': {'featured': None, 'scenes': [], 'resolution_pairs': [], 'dataset_sources': {}},
        '/api/videos': {'videos': []}, '/api/jobs': {'active': None}}
REPLAY_ONLY = '재생 전용 시연 패키지에서는 제공하지 않는 기능입니다(새 영상 처리·추론 없음)'
FINAL_VIEW = '/?view=final'
REQUIRED_DATA = ('results/summary.json', 'results/inputs_manifest.json', 'results/frames.jsonl')
MISSING_DATA_HINT = ('- GitHub Releases의 실행용 ZIP(vision-demo-*.zip)을 받아 전체 압축을 푼 뒤 그 폴더에서 실행하세요.\n'
                     '- Git clone이나 "Source code (zip)"에는 시연 데이터가 없습니다.\n'
                     '- 데이터를 다른 곳에 두었다면 --data <data/experiment 폴더 경로>로 지정하세요.')
CHUNK = 256 * 1024


def load_experiment(base=HERE):
    """replay/experiment.py를 경로로 직접 불러온다(현재 폴더의 같은 이름 모듈에 가려지지 않게). 없으면 None."""
    path = base / 'replay' / 'experiment.py'
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location('vision_demo_replay_experiment', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


experiment = load_experiment()


class HttpError(Exception):
    def __init__(self, code, message, headers=None):
        super().__init__(message)
        self.code, self.message, self.headers = code, message, headers or {}


def host_allowed(value):
    """Host 헤더가 루프백 이름(선택적 숫자 포트)인지. DNS rebinding으로 다른 이름이 오면 거부한다."""
    host = (value or '').strip().lower()
    if host.startswith('['):
        end = host.find(']')
        if end < 0:
            return False
        name, rest = host[1:end], host[end + 1:]
    else:
        name, sep, port = host.partition(':')
        rest = sep + port
    if rest and not (rest.startswith(':') and rest[1:].isdigit()):
        return False
    return name in ALLOWED_HOSTS


def check_data(data_dir):
    """→ (resolve된 데이터 root, None) 또는 (None, 한국어 안내)."""
    path = Path(data_dir).expanduser()
    if not path.is_dir():
        return None, f'시연 데이터 폴더를 찾지 못했습니다: {path}\n{MISSING_DATA_HINT}'
    root = path.resolve()
    missing = []
    for rel in REQUIRED_DATA:
        try:
            experiment.resolve_file(root, rel)
        except experiment.ExperimentError:
            missing.append(rel)
    if missing:
        return None, f'시연 데이터가 불완전합니다({root}). 없는 파일: {", ".join(missing)}\n{MISSING_DATA_HINT}'
    return root, None


def data_counts(root):
    """/healthz용 clip 수와 MP4 수(시작 시 한 번 계산). 심볼릭 링크 폴더는 따라가지 않는다."""
    try:
        clips = json.loads((root / 'results' / 'inputs_manifest.json').read_text(encoding='utf-8')).get('clips')
        clips = len(clips) if isinstance(clips, list) else None
    except (ValueError, OSError, AttributeError):
        clips = None
    videos = 0
    for _, _, files in os.walk(root / 'results'):
        videos += sum(1 for f in files if f.endswith('.mp4'))
    return clips, videos


class Context:
    """요청 처리에 필요한 고정 값. manifest는 임시 폴더의 manifest_demo.json(옆에 experiment.json)."""

    def __init__(self, root, tmp_dir, web_dir):
        tmp = Path(tmp_dir)
        self.root, self.web, self.manifest = root, Path(web_dir), tmp / 'manifest_demo.json'
        self.manifest.write_text(json.dumps({'videos': []}), encoding='utf-8')
        (tmp / experiment.CONFIG_NAME).write_text(json.dumps({'root': str(root)}, ensure_ascii=False), encoding='utf-8')
        clips, videos = data_counts(root)
        self.health = {'ok': True, 'mode': 'replay', 'clips': clips, 'videos': videos}


class ReplayServer(ThreadingHTTPServer):
    """같은 포트를 다른 프로그램과 나눠 쓰지 않는다(사용 중이면 bind 실패 → 안내)."""
    allow_reuse_address = False
    allow_reuse_port = False
    daemon_threads = True

    def server_bind(self):
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):   # Windows: 다른 프로세스의 같은 포트 재사용 차단
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)     # HTTPServer.server_bind의 역방향 DNS 조회(getfqdn)는 생략
        self.server_name, self.server_port = HOST, self.server_address[1]


class Handler(BaseHTTPRequestHandler):
    ctx = None
    server_version = 'vision-demo-replay'
    sys_version = ''
    _head = False

    def log_message(self, fmt, *args):
        pass

    def _headers(self, code, ctype, length, extra=None):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(length))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def _send(self, code, body, ctype, extra=None):
        if isinstance(body, str):
            body = body.encode('utf-8')
        self._headers(code, ctype, len(body), extra)
        if body and not self._head:
            self.wfile.write(body)

    def _json(self, obj, code=200, extra=None):
        self._send(code, json.dumps(obj, ensure_ascii=False, allow_nan=False), 'application/json; charset=utf-8', extra)

    def do_HEAD(self):
        self._head = True
        self.do_GET()

    def do_GET(self):
        try:
            if not host_allowed(self.headers.get('Host')):
                raise HttpError(403, '허용되지 않은 Host입니다. http://127.0.0.1:<포트>/ 로 접속하세요')
            url = urlparse(self.path)
            path, q = url.path, {k: v[0] for k, v in parse_qs(url.query).items()}
            if path in WEB:
                name, ctype = WEB[path]
                self._send(200, (self.ctx.web / name).read_bytes(), ctype)
            elif path == '/favicon.ico':
                self._send(204, b'', 'image/x-icon')
            elif path == '/healthz':
                self._json(self.ctx.health)
            elif path in BOOT and not (path == '/api/jobs' and 'id' in q):
                self._json(BOOT[path])
            elif path == '/api/experiment':
                self._json(experiment.api_payload(self.ctx.manifest))
            elif path == '/api/experiment/frames':
                self._json(experiment.frame_series(self.ctx.manifest, q.get('clip_id', '')))
            elif path in ('/experiment', '/experiment/'):
                self._send(302, b'', 'text/plain; charset=utf-8', {'Location': FINAL_VIEW})
            elif path.startswith('/experiment/'):
                self._file(path[len('/experiment/'):])
            elif path.startswith(('/api/', '/cache/')):
                raise HttpError(404, REPLAY_ONLY)
            else:
                raise HttpError(404, '없는 경로입니다')
        except experiment.ExperimentError as e:
            self._json({'error': e.message}, e.code, e.headers)
        except HttpError as e:
            self._json({'error': e.message}, e.code, e.headers)
        except Exception as e:   # 로컬 경로가 응답에 섞이지 않게 예외 종류만 알린다
            self._json({'error': f'서버 내부 오류({type(e).__name__})'}, 500)

    def _file(self, rel):
        """저장된 실험 파일(읽기 전용). MP4만 단일 bytes Range(206/416)를 지원하고 고정 크기 조각으로 보낸다."""
        path, ctype, extra = experiment.resolve_file(self.ctx.root, rel)
        is_mp4 = path.suffix == '.mp4'
        f = path.open('rb')   # 헤더 전에 열어 두어 열기 실패는 JSON 오류로 응답
        try:
            size = os.fstat(f.fileno()).st_size
            rng = experiment.parse_range(self.headers.get('Range'), size) if is_mp4 else None
            start, end = rng or (0, size - 1)
            length = end - start + 1 if size else 0
            headers = dict(extra)
            if is_mp4:
                headers['Accept-Ranges'] = 'bytes'
            if rng:
                headers['Content-Range'] = f'bytes {start}-{end}/{size}'
            self._headers(206 if rng else 200, ctype, length, headers)
            if self._head:
                return
            try:
                experiment.copy_range(f, self.wfile, start, length)
            except OSError:   # 브라우저가 탐색·중단으로 연결을 끊음: 헤더를 이미 보냈으므로 오류 JSON을 쓰지 않는다
                self.close_connection = True
        finally:
            f.close()

    def _reject(self):
        self._json({'error': '재생 전용 시연 서버라 GET/HEAD 외 요청은 받지 않습니다(새 추론 불가)'}, 405, {'Allow': 'GET, HEAD'})
        self.close_connection = True   # 읽지 않은 요청 본문이 다음 요청으로 해석되지 않게 연결을 닫는다

    do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _reject


def make_server(root, port, tmp_dir, web_dir=None):
    """127.0.0.1에만 바인딩한다(호스트 인자를 받지 않음). 포트가 사용 중이면 OSError."""
    ctx = Context(root, tmp_dir, web_dir or HERE / 'web')
    handler = type('BoundHandler', (Handler,), {'ctx': ctx})
    return ReplayServer((HOST, port), handler)


def port_error_message(port, err):
    codes = {errno.EADDRINUSE, errno.EACCES, 10048, 10013}   # 10048/10013: Windows WSAEADDRINUSE/WSAEACCES(예약 포트)
    if err.errno in codes or getattr(err, 'winerror', None) in codes:
        alt = 8767 if port != 8767 else 8768
        return (f'포트 {port}를 열 수 없습니다(다른 프로그램이 사용 중이거나 예약된 포트).\n'
                f'다른 포트로 실행하세요: python serve.py --port {alt}  (Windows: py -3 serve.py --port {alt})')
    return f'서버를 시작하지 못했습니다(포트 {port}): {type(err).__name__} {err.errno}'


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(CHUNK), b''):
            h.update(block)
    return h.hexdigest()


def verify_package(base=HERE):
    """PACKAGE_MANIFEST.json의 각 파일 크기·SHA256을 확인한다. 0=일치, 1=불일치, 2=manifest 없음/손상."""
    mf = base / 'PACKAGE_MANIFEST.json'
    if not mf.is_file():
        print('PACKAGE_MANIFEST.json이 없습니다. 실행용 ZIP을 압축 해제한 폴더에서 --verify를 실행하세요.')
        return 2
    try:
        files = json.loads(mf.read_text(encoding='utf-8'))['files']
        if not isinstance(files, list):
            raise ValueError
    except (ValueError, KeyError, TypeError, OSError):
        print('PACKAGE_MANIFEST.json을 읽을 수 없습니다(손상).')
        return 2
    bad = []
    for item in files:
        rel = item.get('path') if isinstance(item, dict) else None
        parts = PurePosixPath(rel).parts if isinstance(rel, str) else ()
        if not parts or rel.startswith('/') or '..' in parts or ':' in rel or '\\' in rel:
            bad.append(f'잘못된 항목: {rel!r}')
            continue
        p = base.joinpath(*parts)
        if not p.is_file():
            bad.append(f'없음: {rel}')
        elif p.stat().st_size != item.get('size') or _sha256(p) != item.get('sha256'):
            bad.append(f'내용 불일치: {rel}')
    if bad:
        print(f'패키지 검증 실패: {len(bad)}/{len(files)}개 파일 문제')
        for line in bad[:20]:
            print('  ' + line)
        if len(bad) > 20:
            print(f'  ... 외 {len(bad) - 20}개')
        print('ZIP을 다시 받아 전체 압축을 풀어 보세요.')
        return 1
    print(f'패키지 검증 통과: {len(files)}개 파일의 크기·SHA256 일치')
    return 0


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):   # 한글을 표시할 수 없는 콘솔에서도 안내 출력이 실패하지 않게
        try:
            stream.reconfigure(errors='replace')
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(description='저화질 도로 영상 개선 비교 — 저장된 결과 재생 서버(127.0.0.1 전용)')
    p.add_argument('--port', type=int, default=DEFAULT_PORT, help=f'접속 포트(기본 {DEFAULT_PORT}, 0이면 빈 포트 자동 선택)')
    p.add_argument('--no-browser', action='store_true', help='브라우저를 자동으로 열지 않음')
    p.add_argument('--verify', action='store_true', help='PACKAGE_MANIFEST.json으로 파일 크기·SHA256만 확인하고 종료')
    p.add_argument('--data', help='실험 데이터 폴더(기본: 이 폴더의 data/experiment)')
    args = p.parse_args(argv)
    if args.verify:
        return verify_package(HERE)
    if not 0 <= args.port <= 65535:
        print('--port는 0~65535 사이 숫자여야 합니다.')
        return 2
    if experiment is None:
        print(f'재생 모듈(replay/experiment.py)이 없습니다.\n{MISSING_DATA_HINT}')
        return 2
    missing_web = sorted({name for name, _ in WEB.values() if not (HERE / 'web' / name).is_file()})
    if missing_web:
        print(f'화면 파일(web/{", web/".join(missing_web)})이 없습니다.\n{MISSING_DATA_HINT}')
        return 2
    root, err = check_data(Path(args.data) if args.data else HERE / 'data' / 'experiment')
    if err:
        print(err)
        return 2
    with tempfile.TemporaryDirectory(prefix='vision-demo-') as tmp:
        try:
            server = make_server(root, args.port, tmp)
        except OSError as e:
            print(port_error_message(args.port, e))
            return 2
        url = f'http://{HOST}:{server.server_address[1]}/'
        h = server.RequestHandlerClass.ctx.health
        print(f'저장된 실험 결과 재생 중: {url}  (clip {h["clips"]}개, MP4 {h["videos"]}개, 추론 없음)')
        print('종료하려면 이 창에서 Ctrl+C를 누르세요.')
        if not args.no_browser:
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print('\n시연 서버를 종료합니다.')
        finally:
            server.server_close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
