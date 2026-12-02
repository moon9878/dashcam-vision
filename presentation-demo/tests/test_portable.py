"""재생 서버(serve.py)·패키지 생성기(build_package.py) 테스트. 표준 unittest, 합성 fixture만 쓰고 추론·다운로드는 하지 않는다.

실행(presentation-demo 또는 압축 해제한 vision-demo 폴더에서): python -m unittest discover -s tests -v
"""
import contextlib
import hashlib
import http.client
import importlib.util
import io
import json
import os
import shutil
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
# 개인 경로 fixture. 패키지 최종 경로 검사에 이 파일 자체가 걸리지 않도록 나눠 쓴다.
HOME = '/' + 'Users' + '/alice'
WIN = 'C:' + '\\' + 'Users' + '\\bob'
MP4 = bytes(range(256)) * 40
EXPECT = {'videos': 4, 'quality_rows': 8, 'detection_rows': 12, 'root_csv': 6}
CLIPS, Q_METHODS, D_METHODS = ('c1', 'c2'), ('input', 'gamma_05'), ('input', 'gamma_05', 'reference')
STATE = {}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _experiment_py():
    for p in (HERE / 'replay' / 'experiment.py', HERE.parent / 'nightdemo' / 'experiment.py'):
        if p.is_file():
            return p
    return None


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode('utf-8'))


def _jsonl(rows):
    return ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)


def make_fixture(base, experiment_py):
    app, src = base / 'app', base / 'src'
    _write(app / 'nightdemo' / 'experiment.py', Path(experiment_py).read_bytes())
    for name in ('index.html', 'trends.js', 'unified.js'):
        _write(app / 'nightdemo' / 'web' / name, f'/* {name} */')
    _write(app / 'nightdemo' / 'tool.py', 'X = 1\n')
    _write(app / 'nightdemo' / 'leaky.py', f'DATA = "{HOME}/private"\n')
    _write(app / 'nightdemo' / '.venv' / 'lib.py', 'Y = 2\n')
    _write(app / 'scripts' / 'run.py', 'print(1)\n')

    res = src / 'results'
    clips = [{'id': c, 'title': f'{c} 장면', 'frame_count': 2, 'fps': 30, 'timestamps': [0, 1 / 30], 'width': 640, 'height': 360,
              'source': 'https://example.org/dataset', 'license': 'CC BY-NC 4.0', 'frames_dir': f'{HOME}/frames/{c}'} for c in CLIPS]
    _write(res / 'inputs_manifest.json', json.dumps({'clips': clips}, ensure_ascii=True, indent=2))
    q = [{'clip_id': c, 'method': m, 'frame_id': i, 'timestamp': i / 30, 'niqe': 4.0 + i, 'psnr': None if m == 'input' else 20.5,
          'output_png': f'{c}/{m}/{i:04d}.png'} for c in CLIPS for m in Q_METHODS for i in range(2)]
    q[0]['input_path'] = f'{HOME}/inputs/c1/0000.png'
    _write(res / 'frames.jsonl', _jsonl(q))
    _write(res / 'detection' / 'frames.jsonl', _jsonl(
        {'clip_id': c, 'method': m, 'frame_id': i, 'timestamp': i / 30, 'detection_count': i, 'mean_confidence': 0.5, 'detect_ms': 3}
        for c in CLIPS for m in D_METHODS for i in range(2)))
    _write(res / 'summary.json', json.dumps({'methods': list(Q_METHODS), 'note': 'synthetic'}))
    _write(res / 'common_frame_summary.json', '{}')
    _write(res / 'run_metadata.json', json.dumps({'run': {'started_at': 't0', 'output_root': WIN + '\\out', 'code_sha256': 'abc'}}))
    for name in ('summary', 'common_frame_summary', 'group_summary', 'frames', 'by_condition', 'timing'):
        _write(res / f'{name}.csv', f'clip,path,value\nc1,"{HOME}/x.png",1.5\nc2,rel/out.png,2\n')
    _write(res / 'report.html', f'<html><body><p>{HOME}/exp</p><a href="https://example.org/home/page">src</a></body></html>')
    comparisons = {}
    for c in CLIPS:
        _write(res / c / 'compare_gamma_05.mp4', MP4)
        _write(res / c / 'mosaic_mid.png', b'\x89PNG mosaic')
        _write(res / c / 'frame_0000.png', b'\x89PNG frame')
        _write(res / c / 'clip_meta.json', json.dumps({'id': c}))
        _write(res / 'detection' / c / 'compare_gamma_05.mp4', MP4)
        comparisons[c] = {'comparisons': {'compare_gamma_05.mp4': [1, 2]}}
    _write(res / 'detection' / 'summary.json', json.dumps({
        'status': 'complete', 'generated_at': 't1', 'clips': comparisons,
        'source_frames_sha256': _sha((res / 'frames.jsonl').read_bytes()),
        'source_manifest_sha256': _sha((res / 'inputs_manifest.json').read_bytes())}, indent=2))
    for junk in ('backups/old.json', '.hidden/x.json', 'source_snapshot/s.json', 'c1/clip_meta.json.bak-1'):
        _write(res / junk, '{}')
    _write(src / 'README.md', f'실험 폴더: {HOME}/exp\n')
    _write(src / 'provenance.json', json.dumps({'root': f'{HOME}/exp', 'url': 'https://github.com/example/repo'}))
    _write(src / 'verification.json', json.dumps({'status': 'pass', 'original': True}))
    _write(src / 'browser_verification.json', json.dumps({'status': 'pass'}))
    return src, app


def snapshot(root):
    return {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns, _sha(p.read_bytes()))
            for p in sorted(root.rglob('*')) if p.is_file()}


def setUpModule():
    experiment_py = _experiment_py()
    if experiment_py is None:
        raise unittest.SkipTest('replay/experiment.py 또는 ../nightdemo/experiment.py가 없습니다')
    tmp = tempfile.TemporaryDirectory()
    base = Path(tmp.name)
    bp = _load('vd_build_package', HERE / 'build_package.py')
    src, app = make_fixture(base, experiment_py)
    before = {'src': snapshot(src), 'app': snapshot(app)}
    out, zpath = base / 'out' / 'vision-demo', base / 'dist' / 'vision-demo.zip'
    manifest, zip_size = bp.Builder(src, app, out, zpath, EXPECT).run()
    STATE.update(tmp=tmp, base=base, bp=bp, src=src, app=app, before=before, out=out, zip=zpath, manifest=manifest, zip_size=zip_size,
                 serve=_load('vd_serve', out / 'serve.py'))


def tearDownModule():
    if 'tmp' in STATE:
        STATE['tmp'].cleanup()


class SanitizeTest(unittest.TestCase):
    def test_text_paths_replaced_urls_and_relative_kept(self):
        bp = STATE['bp']
        text, n = bp.sanitize_text(f'a {HOME}/x/y.png, https://example.org/home/p rel/out.png {WIN}\\d\\e.csv')
        self.assertEqual(n, 2)
        self.assertNotIn('alice', text)
        self.assertNotIn('bob', text)
        self.assertIn('https://example.org/home/p', text)
        self.assertIn('rel/out.png', text)

    def test_json_without_paths_keeps_original_bytes(self):
        self.assertEqual(STATE['bp'].sanitize_bytes(b'{"a": 1.50, "b": "rel/x.png"}', '.json'), (None, 0))

    def test_json_escaped_path_and_nan_preserved(self):
        raw = ('{"p": "' + HOME + '/\\ud55c", "v": NaN}').encode()
        new, n = STATE['bp'].sanitize_bytes(raw, '.json')
        self.assertEqual(n, 1)
        self.assertIn('NaN', new.decode())
        self.assertEqual(json.loads(new)['p'], STATE['bp'].MARKER)

    def test_jsonl_changes_only_affected_lines(self):
        first = '{"clip_id": "c1", "v": 1.50}\n'
        new, n = STATE['bp'].sanitize_bytes((first + json.dumps({'p': HOME + '/a'}) + '\n').encode(), '.jsonl')
        self.assertEqual(n, 1)
        self.assertTrue(new.decode().startswith(first))

    def test_scan_finds_escaped_slash_path(self):
        raw = ('{"p": "' + HOME.replace('/', '\\/') + '\\/x"}').encode()
        self.assertTrue(STATE['bp'].find_personal_paths(raw, '.json'))


class BuildTest(unittest.TestCase):
    def test_inputs_unchanged(self):
        self.assertEqual(snapshot(STATE['src']), STATE['before']['src'])
        self.assertEqual(snapshot(STATE['app']), STATE['before']['app'])

    def test_result_selection(self):
        res = STATE['out'] / 'data' / 'experiment' / 'results'
        self.assertTrue((res / 'c1' / 'mosaic_mid.png').is_file())
        self.assertFalse((res / 'c1' / 'frame_0000.png').exists())
        for junk in ('backups', '.hidden', 'source_snapshot', 'c1/clip_meta.json.bak-1'):
            self.assertFalse((res / junk).exists(), junk)
        self.assertEqual(len(list(res.rglob('*.mp4'))), 4)
        self.assertEqual(STATE['manifest']['omitted']['frame_png'], 2)
        data = STATE['out'] / 'data' / 'experiment'
        self.assertTrue((data / 'original_validation' / 'verification.json').is_file())
        v = json.loads((data / 'verification.json').read_text(encoding='utf-8'))
        self.assertEqual((v['mode'], v['original_png_included'], v['source_quality_records'], v['detection_records'], v['videos']),
                         ('replay', False, 8, 12, 4))

    def test_no_personal_paths_and_attribution_kept(self):
        for p in STATE['out'].rglob('*'):
            if p.is_file() and p.suffix in ('.json', '.jsonl', '.csv', '.html', '.md'):
                text = p.read_text(encoding='utf-8')
                self.assertNotIn('alice', text, p)
                self.assertNotIn('bob', text, p)
        res = STATE['out'] / 'data' / 'experiment' / 'results'
        report = (res / 'report.html').read_text(encoding='utf-8')
        self.assertIn('https://example.org/home/page', report)
        self.assertIn('GT', report)
        clip = json.loads((res / 'inputs_manifest.json').read_text(encoding='utf-8'))['clips'][0]
        self.assertEqual((clip['license'], clip['source']), ('CC BY-NC 4.0', 'https://example.org/dataset'))
        self.assertIn('rel/out.png', (res / 'summary.csv').read_text(encoding='utf-8'))

    def test_detection_hashes_regenerated(self):
        res = STATE['out'] / 'data' / 'experiment' / 'results'
        det = json.loads((res / 'detection' / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(det['source_frames_sha256'], _sha((res / 'frames.jsonl').read_bytes()))
        self.assertEqual(det['source_manifest_sha256'], _sha((res / 'inputs_manifest.json').read_bytes()))
        regen = {r['field']: r for r in STATE['manifest']['regenerated_hashes']}
        self.assertEqual(regen['source_frames_sha256']['original'], _sha((STATE['src'] / 'results' / 'frames.jsonl').read_bytes()))
        self.assertIn('source_manifest_sha256', regen)

    def test_research_code_filtered(self):
        rc = STATE['out'] / 'research-code'
        self.assertTrue((rc / 'nightdemo' / 'tool.py').is_file())
        self.assertTrue((rc / 'scripts' / 'run.py').is_file())
        self.assertFalse((rc / 'nightdemo' / 'leaky.py').exists())
        self.assertFalse((rc / 'nightdemo' / '.venv').exists())
        self.assertIn('research-code/nightdemo/leaky.py', [e['path'] for e in STATE['manifest']['excluded']])

    def test_package_manifest_checksums(self):
        m = json.loads((STATE['out'] / 'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
        self.assertEqual((m['mode'], m['original_png_included'], m['results_remeasured']), ('replay', False, False))
        paths = [f['path'] for f in m['files']]
        self.assertNotIn('PACKAGE_MANIFEST.json', paths)
        for f in m['files']:
            self.assertEqual(_sha((STATE['out'] / f['path']).read_bytes()), f['sha256'], f['path'])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(STATE['serve'].verify_package(STATE['out']), 0)

    def test_verify_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write(Path(tmp) / 'a.txt', 'changed')
            _write(Path(tmp) / 'PACKAGE_MANIFEST.json', json.dumps({'files': [{'path': 'a.txt', 'size': 7, 'sha256': '0' * 64}]}))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(STATE['serve'].verify_package(Path(tmp)), 1)

    def test_zip_contents(self):
        with zipfile.ZipFile(STATE['zip']) as z:
            names = z.namelist()
            self.assertTrue(all(n.startswith('vision-demo/') for n in names))
            self.assertIn('vision-demo/PACKAGE_MANIFEST.json', names)
            self.assertEqual(len(names), len(STATE['manifest']['files']) + 1)
            self.assertEqual(z.getinfo('vision-demo/data/experiment/results/c1/compare_gamma_05.mp4').compress_type, zipfile.ZIP_STORED)
            self.assertEqual(z.getinfo('vision-demo/data/experiment/results/summary.json').compress_type, zipfile.ZIP_DEFLATED)
            self.assertEqual((z.getinfo('vision-demo/start_linux.sh').external_attr >> 16) & 0o777, 0o755)
            bat = z.read('vision-demo/start_windows.bat')
            bat.decode('ascii')
            self.assertEqual(bat.count(b'\n'), bat.count(b'\r\n'))
            self.assertNotIn(b'\r\n', z.read('vision-demo/start_macos.command'))
        self.assertLessEqual(STATE['zip_size'], 2 * 1024 ** 3)

    def _build(self, src, out, **kw):
        bp = STATE['bp']
        return bp.Builder(src, STATE['app'], out, kw.get('zip'), EXPECT).run()

    def test_refuses_existing_or_overlapping_output(self):
        bp = STATE['bp']
        with self.assertRaisesRegex(bp.BuildError, '이미 있습니다'):
            self._build(STATE['src'], STATE['out'])
        with self.assertRaisesRegex(bp.BuildError, '겹칩니다'):
            self._build(STATE['src'], STATE['src'] / 'results' / 'pkg')
        with self.assertRaisesRegex(bp.BuildError, '이미 있습니다'):
            self._build(STATE['src'], STATE['base'] / 'new-out', zip=STATE['zip'])
        self.assertFalse((STATE['src'] / 'results' / 'pkg').exists())

    def test_missing_mp4_and_stale_detection_fail(self):
        bp = STATE['bp']
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'src'
            shutil.copytree(STATE['src'], src)
            (src / 'results' / 'detection' / 'c1' / 'compare_gamma_05.mp4').unlink()
            with self.assertRaisesRegex(bp.BuildError, 'MP4'):
                self._build(src, Path(tmp) / 'out1')
            det_path = src / 'results' / 'detection' / 'summary.json'
            det = json.loads(det_path.read_text(encoding='utf-8'))
            det['source_frames_sha256'] = '0' * 64
            det_path.write_text(json.dumps(det), encoding='utf-8')
            _write(src / 'results' / 'detection' / 'c1' / 'compare_gamma_05.mp4', MP4)
            with self.assertRaisesRegex(bp.BuildError, '오래됨'):
                self._build(src, Path(tmp) / 'out2')


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.serve = STATE['serve']
        self.root = (STATE['out'] / 'data' / 'experiment').resolve()
        self.tmp = tempfile.TemporaryDirectory()
        self.server = self.serve.make_server(self.root, 0, self.tmp.name, STATE['out'] / 'web')
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)
        self.tmp.cleanup()

    def req(self, path, method='GET', headers=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        try:
            c.request(method, path, headers={'Host': f'127.0.0.1:{self.port}', **(headers or {})})
            r = c.getresponse()
            return r.status, r.headers, r.read()
        finally:
            c.close()

    def test_health_and_boot_api(self):
        status, _, body = self.req('/healthz')
        self.assertEqual((status, json.loads(body)), (200, {'ok': True, 'mode': 'replay', 'clips': 2, 'videos': 4}))
        self.assertEqual(json.loads(self.req('/api/tuning')[2]), {})
        self.assertEqual(json.loads(self.req('/api/videos')[2]), {'videos': []})
        self.assertEqual(json.loads(self.req('/api/jobs')[2]), {'active': None})
        self.assertIsNone(json.loads(self.req('/api/scenes')[2])['featured'])
        for legacy in ('/api/jobs?id=1', '/api/result?dataset_id=a', '/api/export', '/cache/a/b/c/d.jpg'):
            self.assertEqual(self.req(legacy)[0], 404, legacy)

    def test_experiment_api_uses_package_data(self):
        payload = json.loads(self.req('/api/experiment')[2])
        self.assertTrue(payload['available'])
        self.assertTrue(payload['detection']['available'])
        self.assertIn('verification.json', payload['root_files'])
        frames = json.loads(self.req('/api/experiment/frames?clip_id=c1')[2])
        self.assertTrue(frames['available'])
        self.assertEqual(self.req('/api/experiment/frames?clip_id=..%2Fx')[0], 400)

    def test_static_whitelist_and_methods(self):
        status, headers, body = self.req('/')
        self.assertEqual((status, headers['Content-Type']), (200, 'text/html; charset=utf-8'))
        self.assertEqual(self.req('/unified.js')[1]['Content-Type'], 'text/javascript; charset=utf-8')
        self.assertEqual(self.req('/favicon.ico')[0], 204)
        for path in ('/web/index.html', '/serve.py', '/PACKAGE_MANIFEST.json', '/experiment/results/c1/'):
            self.assertEqual(self.req(path)[0], 404, path)
        status, headers, _ = self.req('/api/jobs', 'POST', {'Content-Type': 'application/json', 'Content-Length': '0'})
        self.assertEqual((status, headers['Allow']), (405, 'GET, HEAD'))

    def test_host_check(self):
        self.assertEqual(self.req('/healthz', headers={'Host': 'evil.example'})[0], 403)
        ok = self.serve.host_allowed
        self.assertTrue(all(ok(h) for h in ('localhost:8765', '127.0.0.1', '[::1]:8765', 'LOCALHOST')))
        self.assertFalse(any(ok(h) for h in ('', 'localhost.evil', '127.0.0.1:abc', '[::1', 'evil:8765')))

    def test_mp4_range_and_head(self):
        url = '/experiment/results/c1/compare_gamma_05.mp4'
        status, headers, body = self.req(url)
        self.assertEqual((status, body, headers['Accept-Ranges']), (200, MP4, 'bytes'))
        status, headers, body = self.req(url, headers={'Range': 'bytes=0-9'})
        self.assertEqual((status, body, headers['Content-Range']), (206, MP4[:10], f'bytes 0-9/{len(MP4)}'))
        self.assertEqual(self.req(url, headers={'Range': 'bytes=-5'})[2], MP4[-5:])
        status, headers, _ = self.req(url, headers={'Range': 'bytes=999999-'})
        self.assertEqual((status, headers['Content-Range']), (416, f'bytes */{len(MP4)}'))
        self.assertEqual(self.req(url, headers={'Range': 'bytes=5-2'})[0], 200)   # 잘못된 범위는 무시하고 전체
        status, headers, body = self.req(url, 'HEAD')
        self.assertEqual((status, body, headers['Content-Length']), (200, b'', str(len(MP4))))
        report = self.req('/experiment/results/report.html')[1]
        self.assertIn("script-src 'none'", report['Content-Security-Policy'])

    def test_traversal_and_symlink_rejected(self):
        for path in ('/experiment/../serve.py', '/experiment/results/..%2F..%2F..%2Fserve.py', '/experiment/results/%2e%2e/README.md',
                     '/experiment/original_validation/verification.json', '/experiment/results/c1/frame_0000.png'):
            self.assertIn(self.req(path)[0], (403, 404), path)
        outside = Path(self.tmp.name) / 'secret.json'
        outside.write_text('{"secret": 1}', encoding='utf-8')
        link = self.root / 'results' / 'escape.json'
        try:
            os.symlink(outside, link)
        except (OSError, NotImplementedError):
            self.skipTest('이 환경에서는 심볼릭 링크를 만들 수 없습니다')
        try:
            status, _, body = self.req('/experiment/results/escape.json')
            self.assertEqual(status, 404)
            self.assertNotIn(b'secret', body)
        finally:
            link.unlink()

    def test_bounded_copy(self):
        exp = self.serve.experiment
        sizes = []

        class Sink:
            def write(self, b):
                sizes.append(len(b))

        data = os.urandom(exp.CHUNK * 3 + 7)
        exp.copy_range(io.BytesIO(data), Sink(), 5, len(data) - 10)
        self.assertEqual(sum(sizes), len(data) - 10)
        self.assertLessEqual(max(sizes), exp.CHUNK)

    def test_port_occupied(self):
        with self.assertRaises(OSError) as cm:
            self.serve.make_server(self.root, self.port, self.tmp.name)
        self.assertIn('--port', self.serve.port_error_message(self.port, cm.exception))

    def test_missing_data_message(self):
        missing = Path(self.tmp.name) / 'nope'
        root, err = self.serve.check_data(missing)
        self.assertIsNone(root)
        self.assertIn('실행용 ZIP', err)
        (missing / 'results').mkdir(parents=True)
        self.assertIn('results/summary.json', self.serve.check_data(missing)[1])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(self.serve.main(['--no-browser', '--data', str(missing)]), 2)
        self.assertIn('--data', out.getvalue())


class ReplayCopyTest(unittest.TestCase):
    def test_replay_experiment_matches_research_code(self):
        a, b = HERE / 'replay' / 'experiment.py', HERE / 'research-code' / 'nightdemo' / 'experiment.py'
        if not (a.is_file() and b.is_file()):
            raise unittest.SkipTest('replay 사본 또는 research-code 원본이 없습니다')
        self.assertEqual(a.read_bytes(), b.read_bytes(), 'replay/experiment.py가 research-code 원본과 달라졌습니다')


if __name__ == '__main__':
    unittest.main()
