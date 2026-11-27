/* 합성 화질 열화 실험(저장된 결과)을 보여 주는 통합 컨트롤러. window.Unified로만 노출한다.
 *
 * - 영상 선택은 #source 하나(optgroup: 깨끗한 참조 소스별, option: 열화 조건). 첫 화면은 항상 실험 화면이다.
 *   캐시 영상 엔진(index.html 본문 스크립트)은 모듈로 유지하지만 목록에 넣지 않으며, init()으로 넘겨받은 hook으로만 호출한다.
 * - 실험 엔진은 아래 X 상태와 x 접두사 id로 같은 문서에 있다. /api/experiment가 없거나 미완료면 사유만 표시한다.
 * - 프레임 추이 그래프(#trendBox)는 하나이며 선택된 쪽 화면 안으로 옮겨 붙인다.
 */
(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const {fmt, isNum} = window.Trends;
  function el(tag, props, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (k === 'text') e.textContent = v; else if (k === 'class') e.className = v; else e.setAttribute(k, v);
    }
    for (const c of kids) if (c !== null && c !== undefined) e.append(c);
    return e;
  }

  // ---------- 최종 실험 (저장된 결과) ----------
  const MODELS = {zerodce: ['zerodce_p1', 'zerodce_p2'], sci: ['sci_p1', 'sci_p2'], ruas: ['ruas_p1', 'ruas_p2'], realesrgan_aux: ['realesrgan_aux'],
                  zerodce_sci: ['zerodce_p1', 'zerodce_sci'], sci_zerodce: ['sci_p1', 'sci_zerodce'],
                  gamma_05: ['gamma_05'], clahe_lab: ['clahe_lab']};
  const BASE_NAMES = {original: '원본', zerodce: 'Zero-DCE++', sci: 'SCI', ruas: 'RUAS', realesrgan_aux: 'Real-ESRGAN (SR 보조)', algorithm: '팀원 알고리즘',
                      zerodce_sci: 'Zero-DCE++ → SCI (교차 체인, ZeroDCE→SCI)', sci_zerodce: 'SCI → Zero-DCE++ (교차 체인, SCI→ZeroDCE)',
                      gamma_05: '감마 보정 γ=0.5 (전통 기법)', clahe_lab: 'CLAHE Lab-L (전통 기법)'};
  const CHAINS = new Set(['zerodce_sci', 'sci_zerodce']);
  // 전통 기법: 열화 입력에 한 번 적용한 단독 결과(1차→2차 아님). 조건은 고정이며 결과를 보고 조정하지 않았다.
  const TRADITIONAL = new Set(['gamma_05', 'clahe_lab']);
  const TRAD_COND = {gamma_05: '감마 보정 조건: y = round(255·(x/255)^γ), γ = 0.5, uint8 LUT',
                     clahe_lab: 'CLAHE 조건: BGR→Lab 변환 후 L 채널만 CLAHE(clipLimit = 2.0, tileGridSize = 8×8), Lab→BGR'};
  const PANEL_TEXT = {realesrgan_aux: '열화 입력·SR 보조', zerodce_sci: '열화 입력·Zero-DCE++ 1차·Zero-DCE++→SCI', sci_zerodce: '열화 입력·SCI 1차·SCI→Zero-DCE++',
                      gamma_05: '열화 입력·감마 보정 결과', clahe_lab: '열화 입력·CLAHE 결과'};
  const REF_NAME = '깨끗한 참조원본(합성 열화 전)';
  const DEFAULT_METRICS = ['niqe', 'brisque', 'psnr', 'ssim', 'lpips', 'mean_luma', 'saturation_fraction', 'dark_fraction', 'enhance_ms', 'cumulative_ms'];
  const DEFAULT_DIR = {niqe: false, brisque: false, psnr: true, ssim: true, lpips: false};
  const FR = ['psnr', 'ssim', 'lpips'];
  const LABELS = {niqe: 'NIQE', brisque: 'BRISQUE', psnr: 'PSNR (dB)', ssim: 'SSIM', lpips: 'LPIPS', mean_luma: '평균 휘도 (0–255)', saturation_fraction: '포화 비율 (0–1)',
                  dark_fraction: '암부 비율 (0–1)', enhance_ms: '개선 (ms/frame)', cumulative_ms: '누적 (ms/frame)'};
  const STATUS = {ok: '완료', pending: '대기', failed: '실패', rejected: '정렬 거부', not_run: '미실행', missing: '없음'};
  const DET_ROOT = '/experiment/results/detection';
  const METHOD_COLORS = {original: '#c0c6cf', zerodce_p1: '#f2b84b', zerodce_p2: '#f2b84b', sci_p1: '#5cc8a8', sci_p2: '#5cc8a8',
                         ruas_p1: '#7fb2ff', ruas_p2: '#7fb2ff', realesrgan_aux: '#d283ff', reference: '#ff9a6b',
                         zerodce_sci: '#ff6f91', sci_zerodce: '#3fd0e0', gamma_05: '#e8e36b', clahe_lab: '#9be36b'};
  const PALETTE = ['#e0605f', '#a0d468', '#ffce54', '#4fc1e9', '#ac92ec', '#ed87bf'];
  // loadSeq: 늦게 끝난 이전 API 응답이 최신 화면을 덮지 않게 한다. vseq/mseq/frameSeq: 영상/이미지/프레임 값 응답이 현재 선택에만 반응하게 한다.
  // yolo: 사용자 선택(null = 아직 정하지 않음 → 탐지 결과가 처음 사용 가능해지면 켬). 다시 읽기 후에도 선택은 유지한다.
  const X = {data: null, reason: null, clip: null, model: 'zerodce', common: false, yolo: null, loadSeq: 0, vseq: 0, mseq: 0,
             frames: null, frameSeq: 0, idx: 0, pendingTime: null, playTok: 0, loading: null};

  function methodName(key) {
    if (key === 'original') { const c = clipMeta(); return c && c.degradation ? `열화 입력 (${c.degradation.label || c.condition || '합성 열화'})` : BASE_NAMES.original; }
    if (key === 'reference') return REF_NAME;
    const m = key.match(/^(.*)_p(\d+)$/);
    if (m && BASE_NAMES[m[1]]) return `${BASE_NAMES[m[1]]} ${m[2]}차${m[2] !== '1' ? `(${Number(m[2]) - 1}차 출력 재입력)` : ''}`;
    const t = key.match(/^algorithm_(.+)$/);
    if (t && BASE_NAMES[t[1]]) return `팀원 알고리즘 → ${BASE_NAMES[t[1]]}`;
    return BASE_NAMES[key] || key;
  }
  const signed = v => isNum(v) ? (v > 0 ? '+' : '') + fmt(v) : 'N/A';
  function xBanner(msg) { $('xBanner').textContent = msg || ''; $('xBanner').hidden = !msg; }
  function link(href, text, download) {
    const a = el('a', {class: 'dl', href, text});
    if (download) a.setAttribute('download', ''); else { a.target = '_blank'; a.rel = 'noopener'; }
    return a;
  }
  const clipPath = (id, file) => `/experiment/results/${encodeURIComponent(id)}/${file}`;

  function clips() {
    const d = X.data, out = [], seen = new Set();
    if (!d) return out;
    for (const c of d.manifest.clips || []) if (c && typeof c.id === 'string') { out.push(c); seen.add(c.id); }
    for (const [id, c] of Object.entries(d.summary.clips || {}))   // manifest에 없는 요약 클립도 표에서는 보이게 한다
      if (!seen.has(id)) out.push({id, title: c.title, reference_type: c.reference_type, fps: c.fps, frame_count: c.frame_count});
    return out;
  }
  const clipMeta = () => clips().find(c => c.id === X.clip) || null;

  // /api/experiment를 (다시) 읽는다. 실패해도 기존 시연에는 영향이 없다.
  function loadExperiment() {
    const seq = ++X.loadSeq;
    X.loading = (async () => {
      try {
        const r = await fetch('/api/experiment', {cache: 'no-store'});
        const body = await r.json().catch(() => ({error: `HTTP ${r.status}`}));
        if (seq !== X.loadSeq) return;
        if (!r.ok) throw new Error(body.error || `HTTP ${r.status}`);
        if (!body.available) { X.data = null; X.reason = body.reason || '사유 없음'; }
        else { X.data = body; X.reason = null; }
      } catch (e) {
        if (seq !== X.loadSeq) return;
        X.data = null; X.reason = `불러오지 못했습니다: ${e.message}`;
      }
      renderSources();
      if (U.mode === 'final') refreshFinal(true);
    })();
    return X.loading;
  }

  // 최종 실험 화면 전체를 현재 X.clip 기준으로 다시 그린다(keepTime: 영상 시점 유지).
  function refreshFinal(keepTime) {
    if (!X.data) {
      $('xMain').hidden = true; pauseFinal();
      xBanner(`실험 결과를 사용할 수 없습니다: ${X.reason || '사유 없음'}`);
      U.panel.clear('실험 결과가 없어 그래프를 표시할 수 없습니다');
      return;
    }
    const list = clips();
    if (!list.some(c => c.id === X.clip)) { X.clip = list.length ? list[0].id : null; renderSources(); }
    if (!X.clip) { $('xMain').hidden = true; xBanner('실험 결과에 데이터셋이 없습니다'); U.panel.clear(''); return; }
    xBanner(X.data.warnings && X.data.warnings.length ? `일부 보조 파일을 읽지 못했습니다: ${X.data.warnings.join(', ')}` : '');
    $('xMain').hidden = false;
    renderClipInfo(); renderYolo(); loadVideo(keepTime); loadMosaic(); renderTable(); renderDetection(); renderDownloads(); renderMeta();
    loadFrames();
  }

  // 탐지 결과(API의 선택 필드). 없거나 오래되면 available=false이고 기존 화면은 그대로 동작한다.
  function det() { const d = X.data && X.data.detection; return d && typeof d === 'object' ? d : null; }
  const detOk = () => { const d = det(); return !!(d && d.available === true); };
  function detClip() {
    const d = det();
    return detOk() && d.clips && typeof d.clips === 'object' && d.clips[X.clip] && typeof d.clips[X.clip] === 'object' ? d.clips[X.clip] : null;
  }
  function detVideo() {   // 이 클립·모델의 박스 비교 영상이 실제로 기록된 경우에만 경로를 준다
    const c = detClip(), name = `compare_${X.model}.mp4`;
    return c && c.comparisons && Array.isArray(c.comparisons[name]) ? `${DET_ROOT}/${encodeURIComponent(X.clip)}/${name}` : null;
  }
  const yoloOn = () => detOk() && X.yolo === true;
  function renderYolo() {
    const box = $('xYolo'), d = det(), ok = detOk();
    if (ok && X.yolo === null) X.yolo = true;   // 처음 사용 가능해지면 기본 켜기(이후 사용자 선택 유지)
    box.disabled = !ok;
    box.checked = ok && X.yolo === true;
    $('xYoloState').textContent = ok ? '' : `(사용 불가: ${(d && d.reason) || '탐지 결과 없음'})`;
  }

  function renderClipInfo() {
    const c = clipMeta() || {id: X.clip}, info = $('xClipInfo');
    const parts = [el('b', {text: c.title || c.id}), el('span', {text: `ID ${c.id}`})];
    parts.push(el('span', {text: `처리·평가 ${isNum(c.width) && isNum(c.height) ? `${c.width}×${c.height}` : 'N/A'}`}));
    parts.push(el('span', {text: `FPS ${isNum(c.fps) ? c.fps : 'N/A'}`}));
    parts.push(el('span', {text: `프레임 ${isNum(c.frame_count) ? c.frame_count : 'N/A'}`}));
    parts.push(el('span', {text: `구간 ${isNum(c.start_sec) ? c.start_sec : '?'}–${isNum(c.end_sec) ? c.end_sec : '?'}초`}));
    if (typeof c.source === 'string' && c.source) {
      const src = /^https:\/\//.test(c.source) ? el('a', {href: c.source, target: '_blank', rel: 'noopener noreferrer', text: '원본 출처'})
                                              : el('span', {text: c.source});
      parts.push(el('span', {}, '출처: ', src));
    }
    if (typeof c.license === 'string' && c.license) parts.push(el('span', {text: `라이선스: ${c.license}`}));
    info.replaceChildren(...parts);
    const dg = c.degradation && typeof c.degradation === 'object' ? c.degradation : null, dBox = $('xDegInfo');
    if (dg) {
      const params = dg.params && typeof dg.params === 'object' ? Object.entries(dg.params).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(', ') : '';
      const rows = [el('div', {}, el('b', {text: `열화 조건: ${dg.label || c.condition}`}), ` (${c.condition || ''}) — ${dg.description || ''}`),
                    el('div', {class: 'note', text: `소스: ${c.source_clip_id || '?'} · 순서: ${dg.order || ''} · 기준 저조도: ${dg.lowlight_formula || ''}`}),
                    el('div', {class: 'note', text: `연산: ${dg.operation || ''}${params ? ` · 파라미터: ${params}` : ''}`})];
      if (dg.seed_rule && c.condition === 'gaussian_noise') rows.push(el('div', {class: 'note', text: `시드: base ${dg.base_seed} · ${dg.seed_rule}`}));
      dBox.replaceChildren(...rows);
      dBox.hidden = false;
    } else { dBox.replaceChildren(); dBox.hidden = true; }
    const b = $('xRefBadge'), t = c.reference_type;
    if (t === 'synthetic' && dg) {
      b.className = 'badge synthetic';
      b.textContent = `⚠ 합성 화질 열화: ${REF_NAME}에 ${dg.label || c.condition}을 합성 — 실제 촬영·센서 물리 모사 아님. PSNR/SSIM/LPIPS는 ${REF_NAME} 기준입니다`;
    } else if (t === 'synthetic') {
      b.className = 'badge synthetic';
      b.textContent = `⚠ 합성 데이터: ${REF_NAME}에 합성 열화를 적용 — 실제 촬영 쌍 아님. PSNR/SSIM/LPIPS는 이 참조 기준입니다`;
    } else if (t === 'none') {
      b.className = 'badge none';
      b.textContent = '참조 없음: 실제 야간 영상 — FR 지표(PSNR/SSIM/LPIPS) 참조 없음, NR 지표(NIQE/BRISQUE)만 계산';
    } else {
      b.className = 'badge other';
      b.textContent = `참조 유형: ${t || '알 수 없음'}`;
    }
  }

  function clipFps() {
    const f = X.frames && X.frames.fps, c = clipMeta();
    return isNum(f) && f > 0 ? f : c && isNum(c.fps) && c.fps > 0 ? c.fps : null;
  }
  function frameCount() {
    const c = clipMeta();
    return X.frames ? X.frames.frame_count : c && isNum(c.frame_count) ? c.frame_count : 0;
  }

  function loadVideo(keepTime) {
    const v = $('xCmp'), seq = ++X.vseq;
    // 메타데이터가 오면 옮겨 갈 시점: 모델/박스 전환은 보던 시점, 새 영상은 0. 그 전에 그래프로 이동하면 seekFinal이 덮어쓴다.
    X.pendingTime = keepTime && isNum(v.currentTime) ? v.currentTime : 0;
    X.playTok++;
    v.pause();
    const boxUrl = yoloOn() ? detVideo() : null;
    const url = boxUrl || clipPath(X.clip, `compare_${X.model}.mp4`);
    $('xVidErr').textContent = '';
    let note = `${methodName(X.model)} 비교 영상(저장된 단일 동기화 MP4: ${PANEL_TEXT[X.model] || '열화 입력·1차·2차'}·${REF_NAME} 패널, 배치는 영상 안 라벨 참고). 자동 재생하지 않습니다. MP4는 표시용이며 색·노이즈는 PNG 모자이크 기준.`;
    if (TRADITIONAL.has(X.model)) note += ` 전통 기법 단독 적용(1차/2차 반복 아님) · ${TRAD_COND[X.model]}. 결과는 별도 실행에서 측정한 저장 값이며 지금 계산하지 않습니다.`;
    if (boxUrl) note += ' YOLO26n 탐지 박스 표시 중: 저장된 탐지 결과로 박스를 그린 별도 영상이며, 화질 지표는 박스 없는 PNG 기준입니다.';
    else if (yoloOn()) note += ' 이 모델의 탐지 박스 영상이 없어 박스 없는 비교 영상을 재생합니다.';
    $('xVidNote').textContent = note;
    v.onloadedmetadata = () => {
      if (seq !== X.vseq) return;
      const t = X.pendingTime;
      X.pendingTime = null;
      if (t > 0) v.currentTime = isNum(v.duration) ? Math.min(t, Math.max(0, v.duration - 0.01)) : t;   // 모델을 바꿔도 같은 시점 유지
      syncCursor();
    };
    v.onerror = () => {
      if (seq !== X.vseq) return;
      const hint = TRADITIONAL.has(X.model) ? ' 전통 기법 영상은 전통 통합 결과 폴더에만 있습니다(scripts/build_traditional_demo.py).' : '';
      $('xVidErr').textContent = `${boxUrl ? '탐지 박스 ' : ''}비교 영상을 불러오지 못했습니다(${X.clip} / ${X.model}).${hint}`;
    };
    v.src = url;
  }

  // 전통 기법을 고르면 열화 입력·감마·CLAHE·참조 모자이크, 그 외에는 기존 모델 모자이크
  const mosaicName = () => TRADITIONAL.has(X.model) ? 'mosaic_mid_traditional.png' : 'mosaic_mid.png';
  function loadMosaic() {
    const img = $('xMosaic'), seq = ++X.mseq, name = mosaicName();
    $('xMosaicErr').textContent = '';
    img.onerror = () => { if (seq === X.mseq) $('xMosaicErr').textContent = `${name}가 없습니다.`; };
    img.src = clipPath(X.clip, name);
  }

  function metricList() {
    const m = X.data.summary.metrics;
    return Array.isArray(m) && m.length ? m.filter(x => typeof x === 'string') : DEFAULT_METRICS;
  }
  function direction() {
    const h = X.data && X.data.summary.higher_is_better;
    return h && typeof h === 'object' ? h : DEFAULT_DIR;
  }
  function header(key, dir) {
    const arrow = key in dir ? (dir[key] ? ' ↑' : ' ↓') : '';
    return `${LABELS[key] || key}${arrow}`;
  }

  function overallCell(key, mm, refType) {
    const m = mm && mm[key];
    if (!m || typeof m !== 'object') return el('td', {text: 'N/A'}, el('span', {class: 'sub', text: '지표 없음'}));
    const main = isNum(m.mean) ? (isNum(m.std) ? `${fmt(m.mean)} ± ${fmt(m.std)}` : fmt(m.mean)) : 'N/A';
    const sub = [`${isNum(m.valid) ? m.valid : '?'}/${isNum(m.total) ? m.total : '?'}`];
    if (!isNum(m.mean) && FR.includes(key) && refType === 'none') sub.push('FR 참조 없음');
    if (isNum(m.delta_original)) sub.push(`Δ원본 ${signed(m.delta_original)} (n=${m.delta_original_n})`);
    if (isNum(m.delta_previous)) sub.push(`Δ이전 ${signed(m.delta_previous)} (n=${m.delta_previous_n})`);
    return el('td', {text: main}, el('span', {class: 'sub', text: sub.join(' · ')}));
  }

  function commonCell(key, method, cc) {
    const c = cc && cc[key];
    if (!c || typeof c !== 'object' || !c.methods) return el('td', {text: '—', title: '공통 프레임 비교 대상 아님(전체 유효 통계 모드에서 확인)'});
    const m = c.methods[method];
    if (!m) return el('td', {text: 'N/A'}, el('span', {class: 'sub', text: '비교 제외'}));
    const td = el('td', {text: isNum(m.mean) ? (isNum(m.std) ? `${fmt(m.mean)} ± ${fmt(m.std)}` : fmt(m.mean)) : 'N/A'});
    const sub = [`공통 n=${isNum(m.common_n) ? m.common_n : '?'}`];
    if (isNum(m.available_n)) sub.push(`유효 ${m.available_n}/${isNum(m.total) ? m.total : '?'}`);
    if (isNum(m.delta_original) && method !== 'original') sub.push(`Δ원본 ${signed(m.delta_original)}`);
    td.append(el('span', {class: 'sub', text: sub.join(' · ')}));
    if (m.best === true) td.append(el('span', {class: 'sub best', text: '★ 이 지표 최고'}));
    return td;
  }

  function renderTable() {
    const d = X.data, sc = (d.summary.clips || {})[X.clip], table = $('xMetrics'), dir = direction();
    const keys = metricList(), ref = sc ? sc.reference_type : (clipMeta() || {}).reference_type;
    const cc = d.common && d.common.clips ? d.common.clips[X.clip] : null;
    const common = X.common && !!cc;
    $('xCommonMode').disabled = !cc;
    $('xDirNote').textContent = Object.entries(dir).map(([k, up]) => `${LABELS[k] || k} ${up ? '높을수록 좋음 ↑' : '낮을수록 좋음 ↓'}`).join(', ');
    $('xModeNote').textContent = !cc ? '공통 프레임 요약 파일 없음'
      : common ? '화질은 지표별로 모든 방식의 공통 프레임 비교. 밝기·비율·시간은 전체 유효 프레임 평균(각 칸에 표본 수 표시).'
               : '기본: 각 방식의 전체 유효 프레임 통계(mean ± std, 유효/전체, Δ는 같은 frame_id 쌍 기준)';
    if (!sc) { table.replaceChildren(el('tr', {}, el('td', {text: '이 데이터셋의 요약(summary.json)이 없습니다'}))); return; }
    const hr = el('tr', {}, el('th', {text: '방식'}), el('th', {text: '상태'}));
    for (const k of keys) {
      const th = el('th', {text: header(k, dir)});
      if (common && cc[k] && isNum(cc[k].common_n)) th.append(el('span', {class: 'sub', text: `공통 n=${cc[k].common_n}`}));
      hr.append(th);
    }
    const rows = [hr], sel = new Set(MODELS[X.model] || []);
    for (const [mk, m] of Object.entries(sc.methods || {})) {
      const tr = el('tr', {class: mk === 'original' ? 'base' : sel.has(mk) ? 'sel' : ''});
      tr.append(el('td', {}, methodName(mk), el('span', {class: 'key', text: mk})));
      const st = el('td', {class: 'status', text: STATUS[m.status] || m.status || '?'});
      if (isNum(m.frames)) st.append(el('span', {class: 'sub', text: `${m.frames}프레임`}));
      if (isNum(m.exact_matches) && m.exact_matches > 0) st.append(el('span', {class: 'sub', text: `PSNR 완전일치 ${m.exact_matches} 제외`}));
      tr.append(st);
      if (!m.metrics || typeof m.metrics !== 'object') {
        tr.append(el('td', {class: 'pending', colspan: String(keys.length), text: m.reason || '지표 없음(결과 미제출)'}));
      } else {
        for (const k of keys) tr.append(common && cc[k] ? commonCell(k, mk, cc) : overallCell(k, m.metrics, ref));
      }
      rows.push(tr);
    }
    table.replaceChildren(...rows);
  }

  const pm = (m, s) => isNum(m) ? (isNum(s) ? `${fmt(m)} ± ${fmt(s)}` : fmt(m)) : 'N/A';
  function detMethodName(key, refType) {
    if (key === 'reference') return refType === 'synthetic' ? `${REF_NAME} — 비교용, 박스 정답 아님` : '참조 (박스 정답 아님)';
    return methodName(key);
  }

  // 화질 표와 분리된 탐지 보조 통계. 토글과 무관하게 측정값을 보여 주며, 없는 값은 N/A(0으로 채우지 않음).
  function renderDetection() {
    const d = det(), table = $('xDetTable');
    if (!detOk()) {
      $('xDetCond').textContent = `탐지 통계 없음: ${(d && d.reason) || '탐지 결과 없음'}`;
      table.replaceChildren();
      $('xDetLinks').replaceChildren();
      return;
    }
    const x = d.detector && typeof d.detector === 'object' ? d.detector : {};
    const sha = typeof x.weights_sha256 === 'string' ? `${x.weights_sha256.slice(0, 12)}…` : 'N/A';
    $('xDetCond').textContent = `고정 조건(모든 방식·참조 동일): ${x.name ?? 'YOLO26n'} · conf ${x.conf ?? 'N/A'} · iou ${x.iou ?? 'N/A'} · imgsz ${x.imgsz ?? 'N/A'}`
      + ` · device ${x.device ?? 'N/A'} · ${x.precision ?? 'N/A'} · torch_threads ${x.torch_threads ?? 'N/A'} · 워밍업 ${x.warmup ?? 'N/A'}회(제외)`
      + ` · 가중치 SHA-256 ${sha}${d.generated_at ? ` · 생성 ${d.generated_at}` : ''}`;
    const c = detClip();
    if (!c || !c.methods || typeof c.methods !== 'object') {
      table.replaceChildren(el('tr', {}, el('td', {text: '이 데이터셋의 탐지 통계가 없습니다'})));
    } else {
      const hr = el('tr', {}, ...['방식', '프레임', '프레임당 탐지 수 (mean ± std)', '총 탐지 수', '박스 confidence 평균', '탐지 시간 (ms/frame, mean ± std)', '클래스별 수']
        .map(t => el('th', {text: t})));
      const rows = [hr], sel = new Set(MODELS[X.model] || []);
      for (const [mk, m] of Object.entries(c.methods)) {
        if (!m || typeof m !== 'object') continue;
        const ref = mk === 'reference';
        const tr = el('tr', {class: ref ? 'ref' : mk === 'original' ? 'base' : sel.has(mk) ? 'sel' : ''});
        tr.append(el('td', {}, detMethodName(mk, c.reference_type), el('span', {class: 'key', text: mk})));
        tr.append(el('td', {text: isNum(m.frames) ? String(m.frames) : 'N/A'}));
        const cnt = el('td', {text: pm(m.detection_count_mean, m.detection_count_std)});
        if (isNum(m.frames_with_detections) && isNum(m.frames)) cnt.append(el('span', {class: 'sub', text: `박스 있는 프레임 ${m.frames_with_detections}/${m.frames}`}));
        tr.append(cnt);
        tr.append(el('td', {text: isNum(m.total_detections) ? String(m.total_detections) : 'N/A'}));
        const conf = el('td', {text: isNum(m.mean_confidence) ? m.mean_confidence.toFixed(3) : 'N/A'});
        if (isNum(m.confidence_denominator)) conf.append(el('span', {class: 'sub', text: m.confidence_denominator === 0 ? '박스 없음' : `분모 박스 ${m.confidence_denominator}개`}));
        tr.append(conf);
        tr.append(el('td', {text: pm(m.detect_ms_mean, m.detect_ms_std)}));
        const cls = m.class_counts && typeof m.class_counts === 'object'
          ? Object.entries(m.class_counts).filter(([, n]) => isNum(n)).sort((a, b) => b[1] - a[1]) : [];
        tr.append(el('td', {class: 'status', text: cls.length ? cls.map(([k, n]) => `${k} ${n}`).join(', ') : m.total_detections === 0 ? '없음' : 'N/A'}));
        rows.push(tr);
      }
      table.replaceChildren(...rows);
    }
    const g = [['frames.csv', '탐지 프레임 CSV'], ['summary.csv', '탐지 요약 CSV'], ['frames.jsonl', '탐지 프레임 JSONL (박스)'], ['summary.json', '탐지 요약 JSON']];
    $('xDetLinks').replaceChildren(el('b', {text: '탐지 결과: '}), ...g.map(([f, t]) => link(`${DET_ROOT}/${f}`, t, true)));
  }

  function renderDownloads() {
    const g = [['report.html', '실험 보고서(HTML)', false], ['summary.csv', '요약 CSV', true], ['summary.json', '요약 JSON', true],
               ['common_frame_summary.csv', '공통 프레임 CSV', true], ['common_frame_summary.json', '공통 프레임 JSON', true],
               ['group_summary.csv', '그룹 요약 CSV', true], ['group_summary.json', '그룹 요약 JSON', true],
               ['frames.csv', '전체 프레임 CSV', true], ['frames.jsonl', '전체 프레임 JSONL', true], ['run_metadata.json', '실행 메타데이터 JSON', true]];
    if (derived()) g.push(['derivation.json', '전통 기법 통합 출처 JSON', true]);
    $('xDlGlobal').replaceChildren(el('b', {text: '전체: '}), ...g.map(([f, t, dl]) => link(`/experiment/results/${f}`, t, dl)));
    const box = yoloOn() ? detVideo() : null;   // 링크도 현재 재생 중인 영상(박스 ON/OFF)에 맞춘다
    const c = [[clipPath(X.clip, mosaicName()), '모자이크 PNG', false],
               [box || clipPath(X.clip, `compare_${X.model}.mp4`), box ? '현재 비교 MP4 (YOLO26n 박스)' : '현재 비교 MP4', true],
               [clipPath(X.clip, 'frames.jsonl'), '프레임 JSONL', true], [clipPath(X.clip, 'clip_meta.json'), '클립 메타 JSON', true]];
    $('xDlClip').replaceChildren(el('b', {text: `선택 데이터셋(${X.clip}): `}), ...c.map(([h, t, dl]) => link(h, t, dl)));
    const v = [['verification.json', '검증'], ['ruas_verification.json', 'RUAS 검증'], ['input_verification.json', '입력 검증'],
               ['provenance.json', '출처 기록'], ['README.md', 'README']];
    // API가 실제로 있다고 한 root 파일만 링크(배열이 없으면 verification 내용이 있을 때 verification.json만 보수적으로)
    const rf = X.data.root_files, have = new Set(Array.isArray(rf) ? rf : X.data.verification ? ['verification.json'] : []);
    const vs = v.filter(([f]) => have.has(f));
    $('xDlVerify').replaceChildren(el('b', {text: '검증·출처: '}),
      ...(vs.length ? vs.map(([f, t]) => link(`/experiment/${f}`, t, false)) : [el('span', {class: 'note', text: '검증 파일 없음'})]));
  }

  // 전통 기법 통합 root(summary.derived)면 그 출처 블록, 아니면 null
  function derived() { const x = X.data && X.data.summary && X.data.summary.derived; return x && typeof x === 'object' ? x : null; }

  function renderMeta() {
    const d = X.data, m = d.metadata, out = [];
    if (m) {
      const env = m.environment || {};
      if (d.summary.suite_version) out.push(el('div', {text: `실험 suite: ${d.summary.suite_version} · 범위 ${d.summary.scope ?? 'N/A'} · 탐지 ${d.summary.detection_status ?? 'N/A'}`}));
      out.push(el('div', {text: `반복(pass): ${m.passes ?? 'N/A'} · 장치: ${env.device ?? 'N/A'} · 시작 ${m.started_at ?? 'N/A'} · 종료 ${m.finished_at ?? 'N/A'} · 실패 기록 ${m.failures ?? 'N/A'}건`}));
      const s = m.settings || {};
      out.push(el('div', {text: `설정: torch_threads ${s.torch_threads ?? 'N/A'} · evaluation_width ${s.evaluation_width ?? 'N/A'} · warmup ${s.warmup ?? 'N/A'}`}));
      for (const [name, x] of Object.entries(m.models || {}))
        out.push(el('div', {class: 'note', text: `${BASE_NAMES[name] || name}: ${x.status ?? '?'} · ${x.device ?? '?'} · ${x.precision ?? '?'} · threads ${x.torch_threads ?? '?'}${x.weights_label ? ` · ${x.weights_label}` : ''}${x.checkpoint_variant ? ` · ckpt ${x.checkpoint_variant}` : ''}${x.error ? ` · 오류: ${x.error}` : ''}`}));
    } else out.push(el('div', {class: 'note', text: 'run_metadata.json 없음'}));
    const dv = derived();
    if (dv) {
      const t = dv.traditional && typeof dv.traditional === 'object' ? dv.traditional : {}, p = t.parameters || {}, env = t.environment || {};
      const ver = t.verification && t.verification.status ? t.verification.status : 'N/A';
      out.push(el('div', {text: `전통 기법 통합(${dv.kind || 'derived'}): 원본 suite ${dv.source_suite_version ?? 'N/A'} · 모델/YOLO/IQA 재실행 없음 · 전통 박스 검증 ${ver}`}));
      for (const k of ['gamma_05', 'clahe_lab'])
        out.push(el('div', {class: 'note', text: `${BASE_NAMES[k]}: ${typeof p[k] === 'string' ? p[k] : TRAD_COND[k]}`}));
      out.push(el('div', {class: 'note', text: `전통 실행 환경: ${Object.entries(env).map(([k, v]) => `${k} ${v}`).join(' · ') || 'N/A'} (시간은 별도 실행 측정, 탐지 시간 미측정 N/A)`}));
    }
    if (d.summary.generated_at) out.push(el('div', {class: 'note', text: `요약 생성: ${d.summary.generated_at}`}));
    $('xRunMeta').replaceChildren(...out);
    const v = d.verification;
    $('xVerifyMeta').replaceChildren(v ? el('div', {text: `검증: ${Object.entries(v).map(([k, x]) => `${k}=${x}`).join(' · ')}`})
                                       : el('div', {class: 'note', text: 'verification.json 없음'}));
    const defs = [];
    const def = d.summary.definition;
    if (def && typeof def === 'object') for (const [k, x] of Object.entries(def)) defs.push(el('dt', {text: k}), el('dd', {text: String(x)}));
    if (d.common && typeof d.common.definition === 'string') defs.push(el('dt', {text: '공통 프레임'}), el('dd', {text: d.common.definition}));
    $('xDefs').replaceChildren(...defs);
  }

  // ---------- 최종 실험: 프레임 값(그래프)과 영상 시점 동기화 ----------
  async function loadFrames() {
    const seq = ++X.frameSeq, clip = X.clip;
    X.frames = null;
    U.panel.clear('프레임별 값을 불러오는 중…');
    let body;
    try {
      const r = await fetch(`/api/experiment/frames?clip_id=${encodeURIComponent(clip)}`, {cache: 'no-store'});
      body = await r.json().catch(() => ({error: `HTTP ${r.status}`}));
      if (!r.ok) throw new Error(body.error || `HTTP ${r.status}`);
    } catch (e) {
      if (seq === X.frameSeq && U.mode === 'final') U.panel.clear(`프레임별 값을 불러오지 못했습니다: ${e.message}`);
      return;
    }
    if (seq !== X.frameSeq || clip !== X.clip || U.mode !== 'final') return;   // 그 사이 다른 영상/화면을 골랐다
    if (!body.available) { U.panel.clear(`프레임별 값 없음: ${body.reason || '사유 없음'}`); return; }
    X.frames = body;
    renderCharts();
    syncCursor();
  }

  function frameIndexAt(t) {
    const fps = clipFps(), n = frameCount();
    if (!fps || !n || !isNum(t)) return 0;
    return Math.max(0, Math.min(n - 1, Math.floor(t * fps + 1e-6)));   // 비교 MP4는 0번 프레임부터 같은 fps로 기록됨
  }
  function syncCursor() {
    if (U.mode !== 'final' || X.pendingTime !== null) return;   // 새 영상 메타데이터 전(이동 예정 시점이 있음)에는 0초 이벤트를 무시
    const v = $('xCmp'), i = frameIndexAt(v.currentTime), n = frameCount(), fps = clipFps();
    X.idx = i;
    const ts = X.frames && X.frames.timestamps[i];
    $('xFrameLabel').textContent = n ? `frame_id ${i} · t=${isNum(ts) ? ts.toFixed(3) : fps ? (i / fps).toFixed(3) : '?'}s · (${i + 1}/${n}) · 비교 영상 재생 위치 기준` : '';
    U.panel.setCursor(i);
  }
  function seekFinal(i) {
    const v = $('xCmp'), fps = clipFps(), n = frameCount();
    if (!fps || !n) return;
    const idx = Math.max(0, Math.min(n - 1, i)), t = (idx + 0.5) / fps;   // 프레임 구간 가운데로 이동(경계 반올림 방지)
    v.pause();
    if (v.readyState >= 1) v.currentTime = isNum(v.duration) ? Math.min(t, Math.max(0, v.duration - 0.001)) : t;
    else X.pendingTime = t;
    X.idx = idx;
    U.panel.setCursor(idx);
    const ts = X.frames && X.frames.timestamps[idx];
    $('xFrameLabel').textContent = `frame_id ${idx} · t=${isNum(ts) ? ts.toFixed(3) : (idx / fps).toFixed(3)}s · (${idx + 1}/${n}) · 비교 영상 재생 위치 기준`;
  }
  function pauseFinal() { const v = $('xCmp'); if (v) v.pause(); X.playTok++; }
  function trackPlayback() {   // 재생 중 커서를 영상 프레임에 맞춘다(일시정지/다른 영상이면 멈춤)
    const tok = ++X.playTok, v = $('xCmp');
    const step = () => { if (tok !== X.playTok || v.paused || U.mode !== 'final') return; syncCursor(); requestAnimationFrame(step); };
    requestAnimationFrame(step);
  }

  // ---------- 통합 그래프 ----------
  const CHART_DEFS = {
    niqe: {title: 'NIQE', unit: '점수 (무참조)'}, brisque: {title: 'BRISQUE', unit: '점수 (무참조)'},
    psnr: {title: 'PSNR', unit: 'dB (참조 기반)'}, ssim: {title: 'SSIM', unit: '0–1 (참조 기반)'}, lpips: {title: 'LPIPS', unit: '거리 (참조 기반)'},
    mean_luma: {title: '평균 휘도', unit: '0–255', dirText: '방향 없음(밝기 자체)'},
    saturation_fraction: {title: '포화 비율', unit: '0–1 (픽셀 비율)', dirText: '낮을수록 포화 적음'},
    dark_fraction: {title: '암부 비율', unit: '0–1 (픽셀 비율)', dirText: '낮을수록 암부 적음'},
    enhance_ms: {title: '개선 시간', unit: 'ms/frame', dirText: '낮을수록 빠름'},
    cumulative_ms: {title: '누적 처리 시간', unit: 'ms/frame (부모 누적 + 이 단계, IQA 제외)', dirText: '낮을수록 빠름'},
    total_ms: {title: '전체 처리 시간', unit: 'ms/frame (개선+탐지)', dirText: '낮을수록 빠름'},
    detect_ms: {title: 'YOLO26n 탐지 시간', unit: 'ms/frame', dirText: '낮을수록 빠름'},
    detection_count: {title: 'YOLO26n 탐지 수', unit: '박스 개수/frame', zero: true, dirText: '정확도 아님(많다고 좋은 것 아님)'},
    mean_confidence: {title: 'YOLO26n 박스 confidence 평균', unit: '0–1 (프레임 내 평균)', dirText: '정확도 아님'},
    f1: {title: '프레임 F1 (GT 기준)', unit: '0–1', dirText: '높을수록 좋음 ↑'},
  };
  const QUALITY_KEYS = ['niqe', 'brisque', 'psnr', 'ssim', 'lpips'];
  const DET_NOTE = '탐지 수·confidence는 정확도가 아닙니다(정답 GT 비교 아님). 탐지 0개는 실제 값 0이며, 박스가 없는 프레임의 confidence는 N/A입니다.';
  const SCATTER_NOTE = '같은 방식·같은 frame_id의 화질 지표(가로)와 탐지 수(세로) 쌍입니다. 관계 확인용이며 인과·정확도를 뜻하지 않습니다. 점을 클릭하면 그 프레임으로 이동합니다.';
  const U = {mode: 'final', legacy: null, panel: null, initial: 'final', userChose: false, legacyResult: null, legacyModel: null, legacyIdx: 0};
  const secondStep = m => /_p[2-9]$/.test(m) || CHAINS.has(m);   // 2단계(같은 모델 2차·교차 체인 둘째 모델)는 점선

  function dirText(key, dir) {
    const c = CHART_DEFS[key];
    if (key in dir) return dir[key] ? '높을수록 좋음 ↑' : '낮을수록 좋음 ↓';
    return c.dirText || '';
  }
  function colorOf(m, k) { return METHOD_COLORS[m] || PALETTE[k % PALETTE.length]; }

  // 원본 대비 Δ: 같은 frame_id 쌍만(한쪽이라도 없으면 N/A). 원본 선은 빼고 0 기준선을 그린다.
  function applyDelta(series, baseKey) {
    const base = series.find(s => s.key === baseKey);
    if (!base) return [];
    return series.filter(s => s.key !== baseKey).map(s => ({...s, label: `${s.label} − 원본`,
      values: s.values.map((v, i) => isNum(v) && isNum(base.values[i]) ? v - base.values[i] : null),
      naText: i => !isNum(base.values[i]) ? `원본 값 없음${base.naText ? ': ' + base.naText(i) : ''}` : s.naText ? s.naText(i) : '값 없음'}));
  }
  function lineCard(key, frames, series, dir, note, open) {
    const delta = $('trendDelta').checked, c = CHART_DEFS[key];
    const ss = delta ? applyDelta(series, 'original') : series;
    return {id: `line:${key}`, title: `${c.title}${key in dir ? (dir[key] ? ' ↑' : ' ↓') : ''}`, sub: `${c.unit}${delta ? ' · 원본 대비 Δ' : ''} · ${dirText(key, dir)}`,
            note, open, data: {kind: 'line', x: frames.x, frameIds: frames.ids, unit: c.unit + (delta ? ' (Δ)' : ''), zero: c.zero && !delta, series: ss,
                               empty: delta && !series.some(s => s.key === 'original') ? '원본 시리즈가 없어 Δ를 계산할 수 없음' : `${c.title}: 모든 방식 값 없음(N/A)`,
                               aria: `${c.title} 프레임 추이`}};
  }
  function scatterCard(key, frames, pairs, dir) {
    const c = CHART_DEFS[key];
    return {id: `scatter:${key}`, title: `${c.title} ↔ 탐지 수`, sub: `가로 ${c.unit} · 세로 박스 개수/frame`, open: key === 'niqe',
            data: {kind: 'scatter', xUnit: `${c.title}${key in dir ? (dir[key] ? ' ↑' : ' ↓') : ''}`, yUnit: '탐지 수(개)', unit: '탐지 수(개)', zero: true,
                   frameIds: frames.ids, series: pairs, empty: `${c.title}와 탐지 수가 함께 있는 프레임 없음`, aria: `${c.title}와 탐지 수 산점도`}};
  }
  function pairPoints(qSeries, dSeries) {
    return qSeries.map(q => {
      const d = dSeries.find(s => s.key === q.key), pts = [];
      if (d) q.values.forEach((v, i) => { if (isNum(v) && isNum(d.values[i])) pts.push([v, d.values[i], i]); });
      return {label: q.label, color: q.color, bold: q.bold, points: pts, emptyReason: d ? '함께 있는 프레임 없음' : '탐지 기록 없음'};
    });
  }

  function finalVisible(methods) {
    if ($('trendAll').checked) return methods;
    const want = new Set(['original', ...(MODELS[X.model] || []), 'realesrgan_aux', 'reference']);   // Set: SR·1차 공유 체인 중복 제거
    return [...want].filter(m => methods.includes(m));
  }
  function renderCharts() {
    if (U.mode === 'final') renderFinalCharts(); else renderLegacyCharts();
  }
  function renderFinalCharts() {
    const P = X.frames;
    if (!P) return;
    const frames = {x: P.timestamps, ids: P.frame_ids}, dir = direction(), sel = new Set(MODELS[X.model] || []);
    const q = P.quality, n = P.frame_count, nulls = () => new Array(n).fill(null);
    const qMethods = finalVisible(q.methods);
    const qSeries = key => qMethods.map((m, k) => {
      const s = q.series[m] || {}, rs = (q.reasons[m] || {})[key];
      return {key: m, label: methodName(m), color: colorOf(m, k), dash: secondStep(m), bold: sel.has(m), values: s[key] || nulls(),
              emptyReason: rs ? rs.join(' / ') : '', naText: i => key === 'psnr' && s.psnr_exact_match && s.psnr_exact_match[i] === true ? '∞ 완전 일치' : rs ? rs[0] : '기록 없음'};
    });
    const ref = P.reference_type;
    const frNote = ref === 'synthetic' ? `참조 기반 지표는 ${REF_NAME} 기준입니다(H.264 주간 영상 디코드·축소 프레임, 실제 촬영 쌍 아님).`
      : ref === 'none' ? '실제 야간 영상이라 참조가 없어 PSNR/SSIM/LPIPS는 N/A가 정상입니다.' : `참조 유형: ${ref || '알 수 없음'}`;
    const groups = [];
    groups.push({title: '화질 지표 프레임 추이', note: `열화 입력·선택 방식(모델 1차/2차 또는 교차 체인, 점선=2단계 · 전통 기법은 단독 1단계)·SR 보조를 표시합니다. ${frNote}`,
                 cards: QUALITY_KEYS.map(k => lineCard(k, frames, qSeries(k), dir, FR.includes(k) ? frNote : '', true))});
    groups.push({title: '밝기·비율·처리 시간 프레임 추이', note: '평균 휘도·포화/암부 비율은 품질 점수가 아니라 영상 상태 측정값입니다. 시간은 저장된 처리 측정값(CPU)입니다.',
                 cards: ['mean_luma', 'saturation_fraction', 'dark_fraction', 'enhance_ms', 'cumulative_ms'].map(k => lineCard(k, frames, qSeries(k), dir, '', true))});
    const D = P.detection;
    let dSeriesCount = [];
    if (D && D.available) {
      const dm = finalVisible(D.methods);
      const dSeries = key => dm.map((m, k) => {
        const s = D.series[m] || {};
        const label = m === 'reference' ? `${REF_NAME}(비교용, 정답 아님)` : methodName(m);
        return {key: m, label, color: colorOf(m, k), dash: secondStep(m), bold: sel.has(m), values: s[key] || nulls(),
                naText: i => key === 'mean_confidence' && s.detection_count && s.detection_count[i] === 0 ? '박스 없음' : '탐지 기록 없음'};
      });
      dSeriesCount = dSeries('detection_count');
      const miss = Object.entries(D.missing_frames || {}).map(([m, k]) => `${methodName(m)} ${k}프레임`);
      groups.push({title: 'YOLO26n 탐지 출력 프레임 추이 (정확도 아님)', note: DET_NOTE + (miss.length ? ` 탐지 기록이 없는 프레임: ${miss.join(', ')}(선이 끊김).` : ''),
                   cards: [lineCard('detection_count', frames, dSeriesCount, dir, '', true), lineCard('mean_confidence', frames, dSeries('mean_confidence'), dir, '', true),
                           lineCard('detect_ms', frames, dSeries('detect_ms'), dir, '', true)]});
    } else {
      groups.push({title: 'YOLO26n 탐지 출력 프레임 추이 (정확도 아님)', note: `탐지 그래프 없음: ${(D && D.reason) || '탐지 결과 없음'}`, cards: []});
    }
    groups.push({title: '화질 지표 ↔ 탐지 수 관계 (산점도)', note: dSeriesCount.length ? SCATTER_NOTE : '탐지 결과가 없어 관계 그래프를 표시하지 않습니다.',
                 cards: dSeriesCount.length ? QUALITY_KEYS.map(k => scatterCard(k, frames, pairPoints(qSeries(k), dSeriesCount), dir)) : []});
    const warn = (P.warnings || []).join(' · ');
    $('trendNote').textContent = warn ? `자료 경고: ${warn}` : '';
    U.panel.render(groups);
    U.panel.setCursor(X.idx);
  }

  function renderLegacyCharts() {
    const r = U.legacyResult, L = U.legacy;
    if (!r) return;
    const frames = {x: r.frames.map(f => f.timestamp_sec), ids: r.frames.map(f => f.frame_id)};
    const vs = r.variants.filter(v => r.variant_status[v] && r.variant_status[v].status === 'ok');
    const dir = DEFAULT_DIR, model = U.legacyModel;
    const reason = (k, rec) => (rec && (rec.quality_errors || {})[k]) || (r.metric_status[k] || {}).reason || '값 없음';
    const get = {
      niqe: x => x.quality.niqe, brisque: x => x.quality.brisque, psnr: x => x.quality.psnr, ssim: x => x.quality.ssim, lpips: x => x.quality.lpips,
      enhance_ms: x => x.timing.enhance_ms, total_ms: x => x.timing.total_ms, detect_ms: x => x.timing.detect_ms,
      detection_count: x => x.detection_count, mean_confidence: x => x.mean_confidence, f1: x => x.detection_eval && x.detection_eval.f1,
    };
    const series = key => vs.map((v, k) => {
      const values = r.frames.map(f => { const x = f.variants[v]; const y = x ? get[key](x) : null; return isNum(y) ? y : null; });
      const naText = i => {
        const x = r.frames[i].variants[v];
        if (!x) return '변형 결과 없음';
        if (key === 'psnr' && x.quality.psnr_exact_match) return '∞ 완전 일치';
        if (QUALITY_KEYS.includes(key)) return reason(key, x);
        if (key === 'mean_confidence' && x.detection_count === 0) return '박스 없음';
        if (key === 'f1') return x.detection_eval ? '정의 안 됨(분모 0)' : '정답 라벨 없음';
        return '값 없음';
      };
      const st = r.metric_status[key];
      return {key: v, label: L.names[v] || v, color: L.colors[v] || colorOf(v, k), bold: v === model, values, naText,
              emptyReason: st && st.reason ? st.reason : ''};
    });
    const groups = [];
    groups.push({title: '화질 지표 프레임 추이', note: '참조 지표(PSNR/SSIM/LPIPS)는 reference_alignment 선언을 신뢰한 계산입니다. 실제 야간 도로 영상에는 정상 조도 정답이 없어 "참조 없음"(N/A)이 정상입니다. Real-ESRGAN은 4배 해상도라 NR 지표 비교에 한계가 있습니다.',
                 cards: QUALITY_KEYS.map(k => lineCard(k, frames, series(k), dir, '', true))});
    groups.push({title: '처리 시간 프레임 추이', note: '평균 휘도·포화/암부 비율은 기존 캐시 결과에 기록되지 않아 최종 실험 영상에서만 제공됩니다. 시간은 처리(CLI) 때 저장한 측정값이며 지금 재생 속도가 아닙니다.',
                 cards: ['enhance_ms', 'total_ms'].map(k => lineCard(k, frames, series(k), dir, '', true))});
    const dCount = series('detection_count');
    const cards = [lineCard('detection_count', frames, dCount, dir, '', true), lineCard('mean_confidence', frames, series('mean_confidence'), dir, '', true),
                   lineCard('detect_ms', frames, series('detect_ms'), dir, '', true)];
    if (r.frames.some(f => Object.values(f.variants).some(x => x && x.detection_eval))) cards.push(lineCard('f1', frames, series('f1'), {f1: true}, 'GT 라벨이 있는 프레임만 값이 있습니다.', true));
    groups.push({title: 'YOLO26n 탐지 출력 프레임 추이 (정확도 아님)', note: DET_NOTE + ` 탐지 기준 conf ${r.tuning && r.tuning.yolo ? r.tuning.yolo.conf : '?'}.`, cards});
    groups.push({title: '화질 지표 ↔ 탐지 수 관계 (산점도)', note: SCATTER_NOTE,
                 cards: QUALITY_KEYS.map(k => scatterCard(k, frames, pairPoints(series(k), dCount), dir))});
    $('trendNote').textContent = r.cache_state && r.cache_state.state === 'stale' ? '경고: stale 캐시 값입니다(현재 입력과 일치하지 않음).' : '';
    U.panel.render(groups);
    U.panel.setCursor(U.legacyIdx);
  }

  // ---------- 통합 영상 선택 ----------
  function setMode(mode) {
    U.mode = mode;
    document.body.classList.toggle('mode-legacy', mode === 'legacy');
    document.body.classList.toggle('mode-final', mode === 'final');
    $(mode === 'final' ? 'xTrendSlot' : 'trendSlot').append($('trendBox'));
  }
  function currentKey() {
    return U.mode === 'final' ? JSON.stringify(['final', X.clip]) : JSON.stringify(['legacy', $('dataset').value, $('video').value]);
  }
  // 목록: 깨끗한 참조 소스별 묶음 → 열화 조건. 캐시 영상 엔진 항목은 넣지 않는다(모듈만 유지).
  function renderSources() {
    const sel = $('source');
    const groups = [], bySource = new Map();
    if (X.data) {
      for (const c of clips()) {
        const key = c.source_clip_id || '';
        if (!bySource.has(key)) bySource.set(key, []);
        bySource.get(key).push(c);
      }
      for (const [src, list] of bySource) {
        const g = el('optgroup', {label: src ? `소스 ${src} · ${REF_NAME} 기반 합성 화질 열화` : '실험 결과'});
        for (const c of list) {
          const dg = c.degradation && typeof c.degradation === 'object' ? c.degradation : null;
          g.append(el('option', {value: JSON.stringify(['final', c.id]),
                                 text: dg ? `${dg.label || c.condition} — ${c.id}` : `${c.title || c.id} (${c.id})${c.reference_type === 'synthetic' ? ' [합성]' : ''}`}));
        }
        groups.push(g);
      }
      if (!groups.length) groups.push(el('option', {value: '', disabled: '', text: '실험 결과에 데이터셋 없음'}));
    } else {
      groups.push(el('option', {value: '', disabled: '', text: X.reason ? `실험 결과 사용 불가: ${X.reason}` : '실험 결과 확인 중…'}));
    }
    sel.replaceChildren(...groups);
    const key = currentKey();
    sel.value = [...sel.options].some(o => o.value === key) ? key : '';
  }
  function enterLegacy() {
    if (U.mode !== 'legacy') {
      pauseFinal(); X.frameSeq++; X.vseq++;
      setMode('legacy');
    }
  }
  function openFinal(clipId) {
    if (U.mode !== 'final') { U.legacy.suspend(); setMode('final'); }
    if (X.clip !== clipId) { X.clip = clipId; X.idx = 0; pauseFinal(); }
    U.panel.clear('');
    refreshFinal(false);
    renderSources();
  }

  function init(legacy) {
    U.legacy = legacy;
    U.panel = new window.Trends.Panel($('trendGrid'), i => {
      if (U.mode === 'final') seekFinal(i); else U.legacy.seek(i);
    });
    const params = new URLSearchParams(location.search);
    U.initial = 'final';   // 'view' 매개변수와 무관하게 실험 화면이 기본(캐시 영상 목록 없음)
    U.initialClip = params.get('clip');
    setMode('final');
    $('source').addEventListener('change', e => {
      let k;
      try { k = JSON.parse(e.target.value); } catch (err) { return; }
      U.userChose = true;
      if (k[0] === 'final') openFinal(k[1]);
      else if (k[0] === 'legacy') { enterLegacy(); U.legacy.open(k[1], k[2]); }
    });
    $('xModel').addEventListener('change', e => {
      X.model = e.target.value;
      if (!X.data || U.mode !== 'final') return;
      loadVideo(true); loadMosaic(); renderTable(); renderDetection(); renderDownloads(); renderFinalCharts();
    });
    $('xYolo').addEventListener('change', e => {   // 같은 시점 유지·일시정지(loadVideo), 통계는 그대로
      X.yolo = e.target.checked;
      if (!X.data) return;
      loadVideo(true); renderDownloads();
    });
    $('xCommonMode').addEventListener('change', e => { X.common = e.target.checked; if (X.data) renderTable(); });
    $('trendDelta').addEventListener('change', renderCharts);
    $('trendAll').addEventListener('change', renderCharts);
    $('xPrev').addEventListener('click', () => seekFinal(X.idx - 1));
    $('xNext').addEventListener('click', () => seekFinal(X.idx + 1));
    const v = $('xCmp');
    for (const ev of ['seeked', 'timeupdate', 'pause']) v.addEventListener(ev, syncCursor);
    v.addEventListener('play', trackPlayback);
    loadExperiment();
  }

  window.Unified = {
    init,
    mode: () => U.mode,
    initialView: () => U.initial,
    userChose: () => U.userChose,   // 사용자가 #source에서 직접 영상을 골랐는지(읽기 전용): 첫 화면 자동 선택이 덮어쓰지 않게 한다
    renderSources,
    reloadExperiment: loadExperiment,
    // 기존 엔진이 결과를 불러오기 시작할 때(사용자 선택·추천 장면·저장된 설정 결과 등): 기존 화면으로 전환
    legacyLoading() { enterLegacy(); U.legacyResult = null; U.panel.clear('영상 결과를 불러오는 중…'); renderSources(); },
    legacyFailed(msg) { if (U.mode === 'legacy') U.panel.clear(msg || ''); },
    legacyResult(r, model) { U.legacyResult = r; U.legacyModel = model; if (U.mode === 'legacy') renderLegacyCharts(); },
    legacyFrame(idx) { U.legacyIdx = idx; if (U.mode === 'legacy') U.panel.setCursor(idx); },
    // 첫 화면: 실험을 열 수 있으면 열고 true. 없으면 실험 화면에 사유만 표시하고 false(캐시 영상으로 넘어가지 않음)
    async openInitialFinal() {
      await X.loading;
      if (U.userChose) return true;
      const list = clips();
      if (!X.data || !list.length) { setMode('final'); refreshFinal(false); return false; }
      openFinal(list.some(c => c.id === U.initialClip) ? U.initialClip : list[0].id);
      return true;
    },
    finalKey(e) {   // 최종 실험 화면 단축키: ←/→ 프레임, 스페이스 재생/정지
      const v = $('xCmp');
      if (e.key === 'ArrowLeft') seekFinal(X.idx - 1);
      else if (e.key === 'ArrowRight') seekFinal(X.idx + 1);
      else if (e.key === ' ') { e.preventDefault(); if (v.paused) v.play().catch(() => {}); else v.pause(); }
    },
  };
})();
