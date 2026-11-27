/* 프레임 추이(선) · 지표↔탐지 수 관계(산점도) 그래프. Canvas만 사용하고 외부 의존성이 없다. window.Trends로만 노출한다.
 *
 * 선 그래프 데이터: {kind: 'line', x: [시간(s)], frameIds: [frame_id], unit, zero, empty, series: [{label, color, values, bold, dash, naText(i)}]}
 *   값이 null인 프레임은 선을 끊는다(0으로 채우지 않음). x(시간)가 단조 증가가 아니면 프레임 순서로 배치한다.
 * 산점도 데이터: {kind: 'scatter', xUnit, yUnit, empty, series: [{label, color, points: [[x, y, 프레임 index]]}]}
 * 클릭하면 onSeek(프레임 index), setCursor(index)는 현재 프레임 세로선/강조를 그린다.
 */
(function () {
  'use strict';
  const H = 200, PAD = {l: 58, r: 12, t: 20, b: 34};
  const isNum = v => typeof v === 'number' && Number.isFinite(v);
  function fmt(v) {   // 원시값을 포맷만 한다
    if (!isNum(v)) return 'N/A';
    const a = Math.abs(v);
    if (a === 0) return '0';
    if (a < 0.001) return v.toExponential(2);
    if (a < 1) return v.toFixed(4);
    if (a < 100) return v.toFixed(3);
    return v.toFixed(1);
  }
  function el(tag, props, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (k === 'text') e.textContent = v; else if (k === 'class') e.className = v; else e.setAttribute(k, v);
    }
    for (const c of kids) if (c !== null && c !== undefined) e.append(c);
    return e;
  }
  const ro = typeof ResizeObserver === 'function'
    ? new ResizeObserver(entries => { for (const e of entries) if (e.target._chart) e.target._chart.layout(); }) : null;

  function range(vals, zero) {
    let lo = Infinity, hi = -Infinity;
    for (const v of vals) if (isNum(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
    if (lo === Infinity) return null;
    if (zero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    if (hi === lo) { const d = Math.abs(hi) * 0.05 || 1; hi += d; if (!(zero && lo === 0)) lo -= d; }
    const p = (hi - lo) * 0.06;
    return [zero && lo === 0 ? 0 : lo - p, hi + p];
  }

  class Chart {
    constructor(host, onSeek) {
      this.host = host; this.onSeek = onSeek; this.data = null; this.cursor = null; this.w = 0;
      host.classList.add('tchart');
      this.canvas = el('canvas', {role: 'img'});
      this.tip = el('div', {class: 'ttip', hidden: ''});
      this.legend = el('div', {class: 'tlegend'});
      host.append(this.canvas, this.tip, this.legend);
      this.base = document.createElement('canvas');
      host._chart = this;
      if (ro) ro.observe(host); else { this._onResize = () => this.layout(); window.addEventListener('resize', this._onResize); }
      this.canvas.addEventListener('mousemove', e => this.hover(e));
      this.canvas.addEventListener('mouseleave', () => { this.tip.hidden = true; });
      this.canvas.addEventListener('click', e => { const h = this.hit(e); if (h && this.onSeek) this.onSeek(h.i); });
    }

    destroy() {
      if (ro) ro.unobserve(this.host); else window.removeEventListener('resize', this._onResize);
      this.host._chart = null;
    }

    setData(d) {
      this.data = d; this.w = 0;
      this.canvas.setAttribute('aria-label', d.aria || '');
      const items = (d.series || []).map(s => {
        const has = d.kind === 'scatter' ? s.points.length > 0 : s.values.some(isNum);
        const sw = el('span', {class: 'sw' + (s.dash ? ' dash' : ''), style: s.dash ? `border-color:${s.color}` : `background:${s.color}`});
        return el('span', {class: has ? '' : 'muted', title: has ? '' : (s.emptyReason || '값 없음')}, sw,
                  `${s.label}${s.bold ? ' (선택)' : ''}${has ? '' : ' — N/A'}${d.kind === 'scatter' && has ? ` n=${s.points.length}` : ''}`);
      });
      this.legend.replaceChildren(...items);
      this.layout();
    }

    setCursor(i) { this.cursor = i; if (this.w) this.paint(); }

    layout() {
      const w = Math.floor(this.host.clientWidth);
      if (!this.data || w <= 0) return;   // 접힌 카드: 펼칠 때 ResizeObserver가 다시 부른다
      if (w !== this.w) { this.w = w; this.renderBase(); }
      this.paint();
    }

    // 정적인 축·선을 base 캔버스에 한 번 그리고, 커서는 paint에서 그 위에 덧그린다(재생 중 다시 계산하지 않음).
    renderBase() {
      const d = this.data, w = this.w, dpr = window.devicePixelRatio || 1;
      for (const c of [this.canvas, this.base]) { c.width = Math.round(w * dpr); c.height = Math.round(H * dpr); }
      this.canvas.style.height = H + 'px';
      const ctx = this.base.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, H);
      ctx.font = '11px sans-serif';
      const pw = w - PAD.l - PAD.r, ph = H - PAD.t - PAD.b;
      this.scale = null;
      let yr, xr = null;
      if (d.kind === 'line') {
        const n = d.frameIds.length;
        const timeAxis = n > 1 && d.x.every(isNum) && d.x.every((t, i) => i === 0 || t > d.x[i - 1]);
        this.pos = d.frameIds.map((_, i) => timeAxis ? d.x[i] : i);
        xr = n > 1 ? [this.pos[0], this.pos[n - 1]] : [this.pos[0] - 1, this.pos[0] + 1];
        yr = range(d.series.flatMap(s => s.values), d.zero);
      } else {
        const pts = d.series.flatMap(s => s.points);
        xr = range(pts.map(p => p[0]), false);
        yr = range(pts.map(p => p[1]), d.zero);
      }
      ctx.fillStyle = '#9aa3ae';
      ctx.fillText(d.unit || '', 4, 12);
      if (!yr || !xr) {
        ctx.textAlign = 'center';
        ctx.fillText(d.empty || '값 없음(N/A)', w / 2, H / 2);
        ctx.textAlign = 'start';
        return;
      }
      const X = v => PAD.l + (xr[1] === xr[0] ? pw / 2 : (v - xr[0]) / (xr[1] - xr[0]) * pw);
      const Y = v => PAD.t + ph - (v - yr[0]) / (yr[1] - yr[0]) * ph;
      this.scale = {X, Y};
      ctx.strokeStyle = '#2b3038'; ctx.lineWidth = 1;
      ctx.textAlign = 'right';
      for (let k = 0; k <= 4; k++) {   // 세로축 눈금
        const v = yr[0] + (yr[1] - yr[0]) * k / 4, y = Math.round(Y(v)) + 0.5;
        ctx.beginPath(); ctx.moveTo(PAD.l, y); ctx.lineTo(PAD.l + pw, y); ctx.stroke();
        ctx.fillText(fmt(v), PAD.l - 4, y + 4);
      }
      ctx.textAlign = 'center';
      if (d.kind === 'line') {   // 가로축: frame_id와 시간
        const n = d.frameIds.length, cnt = Math.max(1, Math.min(n - 1, Math.floor(pw / 80)));
        const seen = new Set();
        for (let k = 0; k <= cnt; k++) {
          const i = n === 1 ? 0 : Math.round(k * (n - 1) / cnt);
          if (seen.has(i)) continue;
          seen.add(i);
          const x = X(this.pos[i]);
          ctx.fillText(`f${d.frameIds[i]}`, x, H - PAD.b + 13);
          if (isNum(d.x[i])) ctx.fillText(`${d.x[i].toFixed(2)}s`, x, H - PAD.b + 26);
        }
      } else {
        for (let k = 0; k <= 4; k++) { const v = xr[0] + (xr[1] - xr[0]) * k / 4; ctx.fillText(fmt(v), X(v), H - PAD.b + 13); }
        ctx.fillText(d.xUnit || '', PAD.l + pw / 2, H - PAD.b + 27);
      }
      ctx.textAlign = 'start';
      ctx.strokeStyle = '#3a404a';
      ctx.strokeRect(PAD.l + 0.5, PAD.t + 0.5, pw, ph);
      if (yr[0] < 0 && yr[1] > 0) {   // Δ 그래프의 0 기준선
        ctx.strokeStyle = '#5b6470'; ctx.setLineDash([2, 3]);
        ctx.beginPath(); ctx.moveTo(PAD.l, Y(0)); ctx.lineTo(PAD.l + pw, Y(0)); ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.save();
      ctx.beginPath(); ctx.rect(PAD.l, PAD.t, pw, ph); ctx.clip();
      if (d.kind === 'line') {
        for (const s of [...d.series].sort((a, b) => !!a.bold - !!b.bold)) {   // 선택 방식을 맨 위에
          ctx.strokeStyle = ctx.fillStyle = s.color; ctx.lineWidth = s.bold ? 2.4 : 1.3;
          ctx.setLineDash(s.dash ? [5, 3] : []);
          ctx.beginPath();
          let pen = false;
          s.values.forEach((v, i) => {
            if (!isNum(v)) { pen = false; return; }
            if (pen) ctx.lineTo(X(this.pos[i]), Y(v)); else ctx.moveTo(X(this.pos[i]), Y(v));
            pen = true;
          });
          ctx.stroke();
          ctx.setLineDash([]);
          s.values.forEach((v, i) => {   // 양옆이 비어 선이 안 그려지는 고립 값은 점으로
            if (isNum(v) && !isNum(s.values[i - 1]) && !isNum(s.values[i + 1])) {
              ctx.beginPath(); ctx.arc(X(this.pos[i]), Y(v), 2.5, 0, 2 * Math.PI); ctx.fill();
            }
          });
        }
      } else {
        for (const s of d.series) {
          ctx.fillStyle = s.color; ctx.globalAlpha = s.bold ? 0.9 : 0.55;
          for (const [x, y] of s.points) { ctx.beginPath(); ctx.arc(X(x), Y(y), s.bold ? 3 : 2.4, 0, 2 * Math.PI); ctx.fill(); }
        }
        ctx.globalAlpha = 1;
      }
      ctx.restore();
    }

    paint() {
      const ctx = this.canvas.getContext('2d'), d = this.data, i = this.cursor;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
      ctx.drawImage(this.base, 0, 0);
      if (!this.scale || !Number.isInteger(i)) return;
      const dpr = window.devicePixelRatio || 1, {X, Y} = this.scale;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (d.kind === 'line') {
        if (i < 0 || i >= d.frameIds.length) return;
        const x = Math.round(X(this.pos[i])) + 0.5;
        ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x, PAD.t); ctx.lineTo(x, H - PAD.b); ctx.stroke();
        for (const s of d.series) {
          if (!isNum(s.values[i])) continue;
          ctx.fillStyle = s.color; ctx.strokeStyle = '#000';
          ctx.beginPath(); ctx.arc(x, Y(s.values[i]), s.bold ? 4 : 3, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
        }
      } else {
        ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5;
        for (const s of d.series) for (const p of s.points) {
          if (p[2] !== i) continue;
          ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 5.5, 0, 2 * Math.PI); ctx.stroke();
        }
      }
    }

    hit(e) {
      const d = this.data;
      if (!d || !this.scale) return null;
      const r = this.canvas.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top, {X, Y} = this.scale;
      if (d.kind === 'line') {
        let best = -1, bd = Infinity;
        this.pos.forEach((p, i) => { const dd = Math.abs(X(p) - px); if (dd < bd) { bd = dd; best = i; } });
        return best < 0 ? null : {i: best, px, py};
      }
      let best = null, bd = 14 * 14;
      for (const s of d.series) for (const p of s.points) {
        const dx = X(p[0]) - px, dy = Y(p[1]) - py, dd = dx * dx + dy * dy;
        if (dd < bd) { bd = dd; best = {i: p[2], s, p, px, py}; }
      }
      return best;
    }

    hover(e) {
      const h = this.hit(e), d = this.data;
      if (!h) { this.tip.hidden = true; return; }
      const rows = [];
      if (d.kind === 'line') {
        rows.push(el('b', {text: `frame_id ${d.frameIds[h.i]}${isNum(d.x[h.i]) ? ` · t=${d.x[h.i].toFixed(3)}s` : ''}`}));
        for (const s of d.series) {
          const v = s.values[h.i];
          const txt = isNum(v) ? fmt(v) : `N/A${s.naText ? ` (${s.naText(h.i)})` : ''}`;
          rows.push(el('div', {}, el('span', {style: `color:${s.color}`, text: '■ '}), `${s.label}: ${txt}`));
        }
        rows.push(el('div', {class: 'muted', text: '클릭: 이 프레임으로 이동'}));
      } else {
        rows.push(el('b', {text: `${h.s.label} · frame_id ${d.frameIds ? d.frameIds[h.i] : h.i}`}));
        rows.push(el('div', {text: `${d.xUnit}: ${fmt(h.p[0])}`}), el('div', {text: `${d.yUnit}: ${fmt(h.p[1])}`}));
        rows.push(el('div', {class: 'muted', text: '클릭: 이 프레임으로 이동'}));
      }
      this.tip.replaceChildren(...rows);
      this.tip.hidden = false;
      const tw = this.tip.offsetWidth, th = this.tip.offsetHeight;
      this.tip.style.left = `${Math.max(0, Math.min(h.px + 12, this.w - tw - 2))}px`;
      this.tip.style.top = `${Math.max(0, Math.min(h.py + 12, H - th))}px`;
    }
  }

  /* 카드 묶음. 같은 id 카드의 접힘 상태는 다시 그려도 유지한다. */
  class Panel {
    constructor(root, onSeek) { this.root = root; this.onSeek = onSeek; this.charts = []; this.open = new Map(); this.cursor = null; }

    clear(text) {
      for (const c of this.charts) c.destroy();
      this.charts = [];
      this.root.replaceChildren(text ? el('div', {class: 'note', text}) : '');
    }

    // groups: [{title, note, cards: [{id, title, sub, note, open, data}]}]
    render(groups) {
      this.clear();
      const out = [];
      for (const g of groups) {
        out.push(el('h4', {text: g.title}));
        if (g.note) out.push(el('div', {class: 'note', text: g.note}));
        if (!g.cards.length) continue;
        const grid = el('div', {class: 'tgrid'});
        for (const c of g.cards) {
          const det = el('details', {class: 'tcard'}, el('summary', {}, c.title, c.sub ? el('span', {class: 'sub', text: c.sub}) : null));
          det.open = this.open.has(c.id) ? this.open.get(c.id) : c.open !== false;
          const host = el('div');
          det.append(host);
          if (c.note) det.append(el('div', {class: 'note', text: c.note}));
          det.addEventListener('toggle', () => this.open.set(c.id, det.open));
          grid.append(det);
          const ch = new Chart(host, i => this.onSeek(i));
          ch.cursor = this.cursor;
          this.charts.push([ch, c.data]);
        }
        out.push(grid);
      }
      this.root.replaceChildren(...out);
      this.charts = this.charts.map(([ch, data]) => { ch.setData(data); return ch; });   // DOM에 붙은 뒤 폭을 재서 그린다
    }

    setCursor(i) { this.cursor = i; for (const c of this.charts) c.setCursor(i); }
  }

  window.Trends = {Chart, Panel, fmt, isNum};
})();
