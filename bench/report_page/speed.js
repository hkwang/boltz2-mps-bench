// Section 1: waterfall, milestone timeline, A/B dot plot.
(function () {
  const R = window.R;
  let wfTarget = 'pdl1_hbr35dm';

  // target switch for the waterfall (a control in the HTML; the script only listens and sets aria-pressed)
  document.querySelectorAll('#wf-target button').forEach((b) => {
    b.addEventListener('click', () => {
      wfTarget = b.dataset.t;
      document.querySelectorAll('#wf-target button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
      dash.draw('waterfall');
    });
  });

  const STEP_LABEL = {
    stock: 'Stock Boltz-2', 1: 'fp32 kernels + start-up', 2: 'Split-fp16 GEMMs', 3: 'fp16 denoiser GEMMs',
    4: 'Fused residual updates', 5: 'Single-product GEMMs', 6: 'No host syncs per step', 7: 'Cold start + store epilogues',
    8: 'fp16 attention inputs', 9: 'Atom attention + raw AdaLN', 10: 'Lazy imports', 11: 'Weights file → GPU',
    12: 'Tensor-op attention',
  };
  const KIND_COLOR = { 'bitwise-or-fp32': 0, validated: 1, reduced: 2 };
  const KIND_TEXT = {
    'bitwise-or-fp32': 'Byte-identical or fp32-accurate', validated: 'Validated, not byte-identical',
    reduced: 'Switches to a labelled reduced-precision mode', start: 'Baseline',
  };

  dash.draw('waterfall', (el) => {
    if (R.pending(el, ['waterfall'])) return;
    R.ready(el);
    const rows = dash.data('waterfall').data.filter((r) => r.target === wfTarget);
    const W = Math.max(300, el.clientWidth);
    const narrow = W < 620;
    const svg = R.svg(el, W, 10, '');
    const labels = rows.map((r) => (r.step === 'stock' ? '' : r.step + ' · ') + STEP_LABEL[r.step]);
    labels.push('Now (s1l)');
    const lw = Math.min(narrow ? 150 : 230, d3.max(labels, (s) => R.textWidth(svg, s, 'r-ink')) + 8);
    const m = { top: 26, right: narrow ? 52 : 110, bottom: 30, left: lw };
    const band = narrow ? 28 : 30;
    const n = rows.length + 1;
    const H = m.top + band * n + m.bottom;
    svg.attr('height', H).attr('viewBox', `0 0 ${W} ${H}`)
      .attr('aria-label', `Waterfall of cold wall time for ${R.TARGET_NAME[wfTarget]} from stock to the current fastest configuration`);
    const x = d3.scaleLinear().domain([0, 62]).range([m.left, W - m.right]);
    const y = (i) => m.top + i * band;
    const bh = band * 0.56;

    // grid + axis
    svg.append('g').attr('transform', `translate(0,${H - m.bottom})`)
      .call(d3.axisBottom(x).ticks(narrow ? 4 : 7).tickSize(-(H - m.top - m.bottom)).tickFormat((d) => d + ' s'))
      .call((g) => g.select('.domain').remove())
      .call((g) => g.selectAll('.tick line').attr('stroke', 'var(--cds-chart-grid)'));

    // references
    R.REFS.forEach((rf) => {
      const g = svg.append('g');
      g.append('line').attr('x1', x(rf.v)).attr('x2', x(rf.v)).attr('y1', m.top - 6).attr('y2', H - m.bottom)
        .style('stroke', 'var(--cds-chart-reference)').attr('stroke-dasharray', '4 3').attr('stroke-width', 1);
      g.append('text').attr('class', 'r-muted').attr('x', x(rf.v)).attr('y', m.top - 10)
        .attr('text-anchor', rf.v > 50 ? 'end' : 'middle').text(narrow && rf.v === 60 ? 'A100' : rf.label);
    });

    const tip = R.tip(el);
    rows.forEach((r, i) => {
      const g = svg.append('g');
      const yy = y(i) + (band - bh) / 2;
      g.append('text').attr('class', 'r-ink').attr('x', m.left - 8).attr('y', y(i) + band / 2).attr('dy', '0.35em')
        .attr('text-anchor', 'end').text(labels[i]);
      const after = +r.after_s;
      if (r.step === 'stock') {
        g.append('rect').attr('x', x(0)).attr('y', yy).attr('width', x(after) - x(0)).attr('height', bh).attr('rx', 3)
          .style('fill', 'var(--cds-chart-muted)');
      } else {
        const before = +r.before_s;
        g.append('rect').attr('x', x(after)).attr('y', yy).attr('width', Math.max(2, x(before) - x(after))).attr('height', bh)
          .attr('rx', 3).style('fill', R.c(KIND_COLOR[r.kind]));
        // connector from previous step's end
        g.append('line').attr('x1', x(before)).attr('x2', x(before)).attr('y1', yy - (band - bh)).attr('y2', yy)
          .style('stroke', 'var(--cds-chart-axis)').attr('stroke-width', 1);
      }
      // run range whisker at the new value
      const lo = R.num(r.after_min_s), hi = R.num(r.after_max_s);
      if (lo != null && hi != null && hi > lo) {
        g.append('line').attr('x1', x(lo)).attr('x2', x(hi)).attr('y1', yy + bh + 3).attr('y2', yy + bh + 3)
          .style('stroke', 'var(--color-fg)').attr('stroke-width', 1.5);
      }
      const label = r.step === 'stock' ? R.fmt1(after) + ' s' : `${d3.format('+.2f')(+r.delta_s)} s → ${R.fmt2(after)}`;
      const lx = r.step === 'stock' ? x(after) + 6 : x(+r.before_s) + 6;
      g.append('text').attr('class', 'r-ink r-num').attr('x', lx).attr('y', y(i) + band / 2).attr('dy', '0.35em')
        .text(narrow && r.step !== 'stock' ? d3.format('+.1f')(+r.delta_s) : label);
      // hit target: whole row
      g.append('rect').attr('x', 0).attr('y', y(i)).attr('width', W).attr('height', band).style('fill', 'transparent')
        .on('pointermove', (ev) => {
          const lines = [[(r.step === 'stock' ? '' : 'Step ' + r.step + ': ') + STEP_LABEL[r.step]], [r.change, 'r-tip-sub'],
            ['Commits: ' + r.commits], ['Config: ' + r.config + ' · ' + KIND_TEXT[r.kind]]];
          if (r.step !== 'stock') {
            lines.push([`${R.fmt2(+r.before_s)} s → ${R.fmt2(after)} s (${d3.format('+.2f')(+r.delta_s)} s, ${d3.format('+.0%')(+r.delta_s / +r.before_s)})`]);
            if (r.delta_lo_s !== '') lines.push([`Change across the 3-run ranges: ${r.delta_lo_s} to ${r.delta_hi_s} s`, 'r-tip-sub']);
            else lines.push(['Run ranges not recorded for this step', 'r-tip-sub']);
          } else if (lo != null) lines.push([`3 runs: ${R.fmt2(lo)}–${R.fmt2(hi)} s`, 'r-tip-sub']);
          tip.show(ev, lines);
        })
        .on('pointerleave', () => tip.hide());
    });
    // total row
    const last = rows[rows.length - 1], first = rows[0];
    const i = rows.length, yy = y(i) + (band - bh) / 2;
    svg.append('line').attr('x1', m.left - 4).attr('x2', W - m.right + 4).attr('y1', y(i) + 1).attr('y2', y(i) + 1)
      .style('stroke', 'var(--cds-chart-axis)');
    svg.append('text').attr('class', 'r-ink').attr('font-weight', 600).attr('x', m.left - 8).attr('y', y(i) + band / 2)
      .attr('dy', '0.35em').attr('text-anchor', 'end').text('Now (s1l)');
    svg.append('rect').attr('x', x(0)).attr('y', yy).attr('width', x(+last.after_s) - x(0)).attr('height', bh).attr('rx', 3)
      .style('fill', R.c(2));
    svg.append('text').attr('class', 'r-ink r-num').attr('font-weight', 600).attr('x', x(+last.after_s) + 6).attr('y', y(i) + band / 2)
      .attr('dy', '0.35em').text(`${R.fmt2(+last.after_s)} s · ${R.fmt1(+first.after_s / +last.after_s)}× stock`);
  });

  // ---------------- timeline (small multiples) ----------------
  const FAMS = [
    ['fp32 default (no env)', -1, 'fp32'], ['fp32-accurate (s32)', 0, 's32'], ['fp16 denoiser (s16)', 3, 's16'], ['fp16 operands (s1)', 2, 's1'],
  ];
  dash.draw('timeline', (el) => {
    if (R.pending(el, ['milestones'])) return;
    R.ready(el);
    const target = el.dataset.target;
    const rows = dash.data('milestones').data.filter((r) => r.target === target);
    const W = Math.max(300, el.clientWidth), H = 320;
    const svg = R.svg(el, W, H, `Cold wall time per configuration across milestones for ${R.TARGET_NAME[target]}, log scale`);
    const m = { top: 14, right: 44, bottom: 64, left: 40 };
    const ms = Array.from(new Set(rows.map((r) => +r.milestone))).sort((a, b) => a - b);
    const commitOf = new Map(rows.map((r) => [+r.milestone, r.commit]));
    const labelOf = new Map(rows.map((r) => [+r.milestone, r.label]));
    const x = d3.scalePoint().domain(ms).range([m.left, W - m.right]).padding(0.3);
    const y = d3.scaleLog().domain([4, 64]).range([H - m.bottom, m.top]);
    const yt = [5, 10, 20, 40, 60];
    svg.append('g').attr('transform', `translate(${m.left},0)`)
      .call(d3.axisLeft(y).tickValues(yt).tickFormat((d) => d + ' s').tickSize(-(W - m.left - m.right)))
      .call((g) => g.select('.domain').remove());
    const every = W < 520 ? 2 : 1;
    svg.append('g').attr('transform', `translate(0,${H - m.bottom})`)
      .call(d3.axisBottom(x).tickValues(ms.filter((d, i) => i % every === 0)).tickFormat((d) => commitOf.get(d)).tickSize(3))
      .call((g) => g.selectAll('text').attr('transform', 'rotate(-40)').attr('text-anchor', 'end').attr('dx', '-0.4em').attr('dy', '0.6em')
        .attr('class', 'r-code'));
    // goals: only 20 and 5 fit; A100 at 60
    R.REFS.forEach((rf) => {
      svg.append('line').attr('x1', m.left).attr('x2', W - m.right).attr('y1', y(rf.v)).attr('y2', y(rf.v))
        .style('stroke', 'var(--cds-chart-reference)').attr('stroke-dasharray', '4 3');
      svg.append('text').attr('class', 'r-muted').attr('x', W - m.right + 4).attr('y', y(rf.v)).attr('dy', '0.35em')
        .text(rf.v === 60 ? 'A100' : rf.v === 20 ? 'goal' : 'stretch');
    });
    const tip = R.tip(el);
    FAMS.forEach(([fam, ci, short]) => {
      const pts = rows.filter((r) => r.family === fam).map((r) => ({ ...r, m: +r.milestone, v: +r.median_s, lo: R.num(r.min_s), hi: R.num(r.max_s) }))
        .sort((a, b) => a.m - b.m);
      if (!pts.length) return;
      const col = ci < 0 ? 'var(--cds-chart-muted)' : R.c(ci);
      svg.append('path').datum(pts).attr('fill', 'none').style('stroke', col).attr('stroke-width', 2)
        .attr('d', d3.line().x((d) => x(d.m)).y((d) => y(d.v)));
      const g = svg.append('g');
      pts.forEach((d) => {
        if (d.lo != null && d.hi != null && d.hi > d.lo) {
          g.append('line').attr('x1', x(d.m)).attr('x2', x(d.m)).attr('y1', y(d.lo)).attr('y2', y(d.hi)).style('stroke', col).attr('stroke-width', 2);
        }
        g.append('circle').attr('cx', x(d.m)).attr('cy', y(d.v)).attr('r', 4).style('fill', col)
          .style('stroke', 'var(--color-panel)').attr('stroke-width', 2);
        g.append('circle').attr('cx', x(d.m)).attr('cy', y(d.v)).attr('r', 11).style('fill', 'transparent')
          .on('pointermove', (ev) => tip.show(ev, [
            [`${d.config_tag} at ${d.commit}`], [labelOf.get(d.m), 'r-tip-sub'], [fam],
            [`Median ${R.fmt2(d.v)} s` + (d.lo != null ? ` · range ${R.fmt2(d.lo)}–${R.fmt2(d.hi)} s` : ' · range not recorded')],
            [d.runs_s ? 'Runs: ' + d.runs_s + ' s' : 'From ' + d.source, 'r-tip-sub'],
          ]))
          .on('pointerleave', () => tip.hide());
      });
      const lastPt = pts[pts.length - 1];
      if (short !== 'fp32') {
        svg.append('text').attr('class', 'r-ink r-num').attr('x', x(lastPt.m) + 7).attr('y', y(lastPt.v)).attr('dy', '0.35em')
          .text(short);
      }
    });
    svg.append('text').attr('class', 'r-muted').attr('x', m.left).attr('y', H - 4).text('Milestone commit (oldest → newest)');
  });

  // ---------------- A/B dot plot ----------------
  dash.draw('ab', (el) => {
    if (R.pending(el, ['ab'])) return;
    R.ready(el);
    const target = el.dataset.target;
    const rows = dash.data('ab').data.filter((r) => r.target === target);
    const W = Math.max(300, el.clientWidth);
    const svg = R.svg(el, W, 10, '');
    const labels = rows.map((r) => `${r.commit} · ${r.config}`);
    const lw = d3.max(labels, (s) => R.textWidth(svg, s, 'r-ink')) + 10;
    const m = { top: 8, right: 16, bottom: 34, left: Math.min(lw, W * 0.45) };
    const band = 38, H = m.top + band * rows.length + m.bottom;
    svg.attr('height', H).attr('viewBox', `0 0 ${W} ${H}`)
      .attr('aria-label', `Change in prediction-step time per commit for ${R.TARGET_NAME[target]}, paired off/on runs`);
    const all = rows.flatMap((r) => {
      const off = r.off_runs_s.split(' ').map(Number), on = r.on_runs_s.split(' ').map(Number);
      return off.map((o, i) => on[i] - o);
    });
    const lo = Math.min(0, d3.min(all)), hi = Math.max(0, d3.max(all));
    const pad = (hi - lo) * 0.12 || 0.05;
    const x = d3.scaleLinear().domain([lo - pad, hi + pad]).range([m.left, W - m.right]).nice();
    svg.append('g').attr('transform', `translate(0,${H - m.bottom})`)
      .call(d3.axisBottom(x).ticks(W < 420 ? 3 : 5).tickFormat((d) => d3.format('+.2~f')(d) + ' s').tickSize(-(H - m.top - m.bottom)))
      .call((g) => g.select('.domain').remove());
    svg.append('line').attr('x1', x(0)).attr('x2', x(0)).attr('y1', m.top).attr('y2', H - m.bottom)
      .style('stroke', 'var(--cds-chart-axis)').attr('stroke-width', 1.5);
    const tip = R.tip(el);
    rows.forEach((r, i) => {
      const yc = m.top + band * i + band / 2;
      const off = r.off_runs_s.split(' ').map(Number), on = r.on_runs_s.split(' ').map(Number);
      const pairs = off.map((o, k) => on[k] - o);
      const col = r.commit === 'uncommitted' ? 'var(--cds-chart-muted)' : R.c(0);
      svg.append('text').attr('class', 'r-ink').attr('x', m.left - 8).attr('y', yc).attr('dy', '0.35em').attr('text-anchor', 'end')
        .text(labels[i]);
      svg.append('line').attr('x1', x(+r.delta_s)).attr('x2', x(+r.delta_s)).attr('y1', yc - 10).attr('y2', yc + 10)
        .style('stroke', 'var(--color-fg)').attr('stroke-width', 2);
      pairs.forEach((p, k) => {
        svg.append('circle').attr('cx', x(p)).attr('cy', yc + (k - (pairs.length - 1) / 2) * 5).attr('r', 4).style('fill', col)
          .style('stroke', 'var(--color-panel)').attr('stroke-width', 2);
      });
      svg.append('rect').attr('x', 0).attr('y', yc - band / 2).attr('width', W).attr('height', band).style('fill', 'transparent')
        .on('pointermove', (ev) => tip.show(ev, [
          [`${r.commit}: ${r.change}`], [`Config ${r.config} · ${r.n_pairs} off/on pairs`, 'r-tip-sub'],
          [`Median ${R.fmt2(+r.off_median_s)} → ${R.fmt2(+r.on_median_s)} s (${d3.format('+.3f')(+r.delta_s)} s, ${d3.format('+.1%')(+r.delta_s / +r.off_median_s)})`],
          [`Paired changes: ${pairs.map((p) => d3.format('+.3f')(p)).join(', ')} s`, 'r-tip-sub'],
        ]))
        .on('pointerleave', () => tip.hide());
    });
  });
})();
