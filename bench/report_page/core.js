// Shared helpers, calculations and headline figures.
(function () {
  const R = (window.R = window.R || {});
  R.num = (v) => (v === '' || v == null ? null : +v);
  R.fmt1 = d3.format('.1f');
  R.fmt2 = d3.format('.2f');
  R.TARGET_NAME = { pdl1_hbr35dm: 'pdl1', l0092_gal: 'l0092' };
  R.REJECTED = new Set(['tri16', 'bf16', 'fast_v3', 'f32t']);
  R.c = (i) => dash.colors[i % dash.colors.length];

  // series colors as CSS variables so the HTML legends match the charts
  document.querySelectorAll('.r-page').forEach((el) => {
    for (let i = 0; i < 4; i++) el.style.setProperty('--r-c' + i, R.c(i));
  });

  R.ok = (...ids) => ids.every((id) => dash.data(id).status === 'ok');
  R.failed = (...ids) => ids.some((id) => dash.data(id).status === 'error');

  // placeholder / error handling for a drawing
  R.pending = (el, ids, minH) => {
    if (R.ok(...ids)) return false;
    el.replaceChildren();
    if (R.failed(...ids)) {
      const p = document.createElement('p');
      p.className = 'r-fail';
      p.textContent = 'This chart could not load its data.';
      el.append(p);
    } else {
      el.classList.add('dash-skeleton');
    }
    return true;
  };
  R.ready = (el) => el.classList.remove('dash-skeleton');

  // tooltip inside a chart container (container is position: relative)
  R.tip = (el) => {
    let t = el.querySelector(':scope > .r-tip');
    if (!t) {
      t = document.createElement('div');
      t.className = 'r-tip';
      t.hidden = true;
      el.append(t);
    }
    return {
      show(ev, lines) {
        t.replaceChildren();
        lines.forEach(([txt, cls], i) => {
          const d = document.createElement('div');
          if (i === 0) {
            const b = document.createElement('b');
            b.textContent = txt;
            d.append(b);
          } else d.textContent = txt;
          if (cls) d.className = cls;
          t.append(d);
        });
        t.hidden = false;
        const box = el.getBoundingClientRect();
        let x = ev.clientX - box.left + 12, y = ev.clientY - box.top + 12;
        const w = t.offsetWidth, h = t.offsetHeight;
        if (x + w > box.width) x = Math.max(0, ev.clientX - box.left - w - 12);
        if (y + h > box.height + 40) y = Math.max(0, ev.clientY - box.top - h - 12);
        t.style.left = x + 'px';
        t.style.top = y + 'px';
      },
      hide() { t.hidden = true; },
    };
  };

  // width of a text as drawn in an svg
  R.textWidth = (svg, s, cls) => {
    const t = svg.append('text').attr('class', cls || 'r-muted').text(s);
    const w = t.node().getComputedTextLength();
    t.remove();
    return w;
  };

  R.svg = (el, w, h, label) => {
    el.querySelectorAll(':scope > svg').forEach((s) => s.remove());
    return d3.select(el).insert('svg', ':first-child').attr('width', w).attr('height', h)
      .attr('viewBox', `0 0 ${w} ${h}`).attr('role', 'img').attr('aria-label', label);
  };

  // reference lines (A100 / goals) on an x or y scale
  R.REFS = [
    { v: 60, label: 'A100 ≈ 60 s' },
    { v: 20, label: '20 s goal' },
    { v: 5, label: '5 s stretch' },
  ];
})();

// ---- calculations readers can inspect ----
dash.calc('headline', {
  inputs: ['waterfall'],
  title: 'Speed-up over stock, fastest configuration',
  description: 'Stock cold wall time divided by the cold wall time after the last step (s1l), per target.',
  fn: (waterfall) => ['l0092_gal', 'pdl1_hbr35dm'].map((target) => {
    const stock = waterfall.find((r) => r.step === 'stock' && r.target === target);
    const now = waterfall.find((r) => r.step === '12' && r.target === target);
    const speedup = stock && now ? Math.round((+stock.after_s / +now.after_s) * 10) / 10 : null;
    return { target, stock_s: stock ? +stock.after_s : null, now_s: now ? +now.after_s : null, speedup };
  }),
});

dash.calc('seed_match', {
  inputs: ['seeds'],
  title: 'l0092 seeds in the same fold mode as fp32',
  description: 'Per configuration: how many of seeds 0-19 land in the same fold mode (A: Ca RMSD to the A100 fold under 3 A) as fp32 on that seed.',
  fn: (seeds) => {
    const by = d3.rollup(seeds, (v) => ({ matched: d3.sum(v, (r) => +r.same_mode), n: v.length }), (r) => r.config);
    return Array.from(by, ([config, x]) => ({ config, matched: x.matched, n: x.n }));
  },
});

// ---- headline figures ----
(function () {
  const R = window.R;
  const cell = (step, target, f) => {
    const w = dash.data('waterfall');
    if (w.status !== 'ok') return null;
    const r = w.data.find((x) => x.step === step && x.target === target);
    return r ? r[f] : null;
  };
  const put = (el, v) => {
    if (v == null || v === '') {
      el.textContent = '—';
      if (dash.data('waterfall').status === 'loading') el.classList.add('dash-skeleton');
      return;
    }
    el.classList.remove('dash-skeleton');
    el.textContent = v;
  };
  const head = (target) => {
    const h = dash.data('headline');
    if (h.status !== 'ok' || !h.data) return null;
    const r = h.data.find((x) => x.target === target);
    return r && r.speedup != null ? String(r.speedup) : null;
  };
  dash.draw('t-l', (el) => put(el, cell('12', 'l0092_gal', 'after_s')));
  dash.draw('t-p', (el) => put(el, cell('12', 'pdl1_hbr35dm', 'after_s')));
  dash.draw('t-px', (el) => put(el, head('pdl1_hbr35dm')));
  dash.draw('k-l', (el) => put(el, cell('12', 'l0092_gal', 'after_s')));
  dash.draw('k-p', (el) => put(el, cell('12', 'pdl1_hbr35dm', 'after_s')));
  dash.draw('k-l-s', (el) => put(el, cell('stock', 'l0092_gal', 'after_s')));
  dash.draw('k-p-s', (el) => put(el, cell('stock', 'pdl1_hbr35dm', 'after_s')));
  dash.draw('k-l-x', (el) => put(el, head('l0092_gal')));
  dash.draw('k-p-x', (el) => put(el, head('pdl1_hbr35dm')));
  dash.draw('k-l-lo', (el) => put(el, cell('12', 'l0092_gal', 'after_min_s')));
  dash.draw('k-l-hi', (el) => put(el, cell('12', 'l0092_gal', 'after_max_s')));
  dash.draw('k-p-lo', (el) => put(el, cell('12', 'pdl1_hbr35dm', 'after_min_s')));
  dash.draw('k-p-hi', (el) => put(el, cell('12', 'pdl1_hbr35dm', 'after_max_s')));
  dash.draw('k-32', (el) => {
    const m = dash.data('milestones');
    const r = m.status === 'ok' ? m.data.find((x) => x.config_tag === 's32j' && x.target === 'pdl1_hbr35dm') : null;
    put(el, r ? r.median_s : null);
  });
  const warm = (t) => {
    const m = dash.data('warm');
    const r = m.status === 'ok' ? m.data.find((x) => x.target === t) : null;
    return r ? r.median_s : null;
  };
  dash.draw('k-w', (el) => put(el, warm('pdl1_hbr35dm')));
  dash.draw('k-wl', (el) => put(el, warm('l0092_gal')));

  dash.draw('warmtable', (tb) => {
    const m = dash.data('warm');
    tb.replaceChildren();
    if (m.status !== 'ok') return;
    m.data.forEach((r) => {
      const tr = document.createElement('tr');
      [r.target, r.median_s, r.min_s, r.max_s].forEach((v, i) => {
        const td = document.createElement('td');
        td.textContent = v;
        if (i) td.className = 'r-num';
        tr.append(td);
      });
      tb.append(tr);
    });
  });
})();
