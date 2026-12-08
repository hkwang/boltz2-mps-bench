// Section 2 (seed grid, crystal deltas, kernel error) and section 3 (commit ledger).
(function () {
  const R = window.R;
  const PREC_SHORT = (p) => p.replace(' (rejected)', '').replace('fp16 operands', 'fp16 operands').replace('fp32 reference', 'stock fp32');

  // ---------------- l0092 seed grid ----------------
  dash.draw('seeds', (el) => {
    if (R.pending(el, ['seeds'])) return;
    R.ready(el);
    const rows = dash.data('seeds').data;
    const cfgs = Array.from(new Set(rows.map((r) => r.config)));
    const byCfg = d3.group(rows, (r) => r.config);
    const W = Math.max(300, el.clientWidth);
    const svg = R.svg(el, W, 10, '');
    const label = (c) => {
      const r = byCfg.get(c)[0];
      return `${c} · ${r.commit}`;
    };
    const lw = Math.min(W * 0.36, d3.max(cfgs, (c) => R.textWidth(svg, label(c), 'r-ink')) + 10);
    const rightW = 92;
    const cell = Math.max(9, Math.min(24, Math.floor((W - lw - rightW) / 20)));
    const gap = 2;
    const m = { top: 22, left: lw };
    const H = m.top + cfgs.length * (cell + gap) + 8;
    svg.attr('height', H).attr('viewBox', `0 0 ${W} ${H}`)
      .attr('aria-label', 'Grid of l0092 seeds 0 to 19 by configuration, showing fold mode and agreement with fp32');
    // seed numbers
    for (let s = 0; s < 20; s++) {
      if (cell < 14 && s % 5) continue;
      svg.append('text').attr('class', 'r-muted r-num').attr('x', m.left + s * (cell + gap) + cell / 2).attr('y', m.top - 8)
        .attr('text-anchor', 'middle').text(s);
    }
    svg.append('text').attr('class', 'r-muted').attr('x', m.left - 8).attr('y', m.top - 8).attr('text-anchor', 'end').text('seed');
    const tip = R.tip(el);
    const match = new Map((dash.data('seed_match').status === 'ok' ? dash.data('seed_match').data : []).map((r) => [r.config, r]));
    cfgs.forEach((c, i) => {
      const y = m.top + i * (cell + gap);
      const rs = byCfg.get(c);
      const rejected = R.REJECTED.has(c);
      svg.append('text').attr('class', rejected ? 'r-muted' : 'r-ink').attr('x', m.left - 8).attr('y', y + cell / 2).attr('dy', '0.35em')
        .attr('text-anchor', 'end').text(label(c));
      rs.forEach((r) => {
        const x = m.left + +r.seed * (cell + gap);
        const g = svg.append('g');
        g.append('rect').attr('x', x).attr('y', y).attr('width', cell).attr('height', cell).attr('rx', 3)
          .style('fill', r.mode === 'A' ? R.c(0) : 'var(--cds-chart-muted)');
        if (r.same_mode !== '1') {
          g.append('rect').attr('x', x + 1).attr('y', y + 1).attr('width', cell - 2).attr('height', cell - 2).attr('rx', 2)
            .style('fill', 'none').style('stroke', 'var(--cds-chart-status-critical)').attr('stroke-width', 2);
          if (cell >= 12) {
            g.append('text').attr('x', x + cell / 2).attr('y', y + cell / 2).attr('dy', '0.35em').attr('text-anchor', 'middle')
              .style('fill', 'var(--cds-chart-status-critical)').style('font-size', Math.round(cell * 0.7) + 'px').attr('font-weight', 700).text('×');
          }
        }
        g.append('rect').attr('x', x - 1).attr('y', y - 1).attr('width', cell + gap).attr('height', cell + gap).style('fill', 'transparent')
          .on('pointermove', (ev) => tip.show(ev, [
            [`${c}, seed ${r.seed}`], [`${PREC_SHORT(r.precision)} · commit ${r.commit}`, 'r-tip-sub'],
            [`Cα RMSD to the A100 fold: ${R.fmt2(+r.ca_rmsd_A)} Å (mode ${r.mode})`],
            [`fp32 on this seed: ${R.fmt2(+r.fp32_ca_rmsd_A)} Å (mode ${r.fp32_mode})`],
            [r.same_mode === '1' ? 'Same mode as fp32' : 'Different mode from fp32', 'r-tip-sub'],
          ]))
          .on('pointerleave', () => tip.hide());
      });
      const mm = match.get(c);
      if (mm) {
        const all = mm.matched === mm.n && mm.n === 20;
        const tx = m.left + 20 * (cell + gap) + 8;
        svg.append('text').attr('x', tx).attr('y', y + cell / 2).attr('dy', '0.35em').attr('class', 'r-num')
          .style('fill', all ? 'var(--color-ok)' : 'var(--color-bad)').style('font-size', 'var(--cds-font-size-caption)')
          .attr('font-weight', 600).text(`${all ? '✓' : '✕'} ${mm.matched}/${mm.n}`);
      }
    });
  });

  // ---------------- crystal deltas ----------------
  dash.draw('crystal', (el) => {
    if (R.pending(el, ['crystal', 'spread'])) return;
    R.ready(el);
    const rows = dash.data('crystal').data;
    const spread = dash.data('spread').data.map((r) => +r.ca_spread_A);
    const cfgs = Array.from(new Set(rows.map((r) => r.config)));
    const byCfg = d3.group(rows, (r) => r.config);
    const W = Math.max(300, el.clientWidth);
    const svg = R.svg(el, W, 10, '');
    const label = (c) => `${c} · ${byCfg.get(c)[0].commit}`;
    const lw = Math.min(W * 0.36, d3.max(cfgs, (c) => R.textWidth(svg, label(c), 'r-ink')) + 10);
    const narrow = W < 560;
    const m = { top: 30, right: narrow ? 12 : 96, bottom: 34, left: lw };
    const band = 26;
    const H = m.top + band * cfgs.length + m.bottom;
    svg.attr('height', H).attr('viewBox', `0 0 ${W} ${H}`)
      .attr('aria-label', 'Absolute change in Cα RMSD to crystal versus fp32 per run, by configuration, log scale');
    const FLOOR = 1e-6;
    const x = d3.scaleLog().domain([FLOOR, 0.3]).range([m.left, W - m.right]).clamp(true);
    svg.append('g').attr('transform', `translate(0,${H - m.bottom})`)
      .call(d3.axisBottom(x).tickValues([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]).tickFormat((d) => (d === FLOOR ? '≤1e-6' : d3.format('~g')(d)) + (d === 0.1 ? ' Å' : ''))
        .tickSize(-(H - m.top - m.bottom)))
      .call((g) => g.select('.domain').remove());
    // fp32 seed-to-seed spread band
    const s0 = d3.min(spread), s1 = d3.max(spread);
    svg.append('rect').attr('x', x(s0)).attr('y', m.top - 6).attr('width', x(s1) - x(s0)).attr('height', H - m.top - m.bottom + 6)
      .style('fill', 'var(--cds-chart-reference)').style('opacity', 0.18);
    svg.append('text').attr('class', 'r-muted').attr('x', x(s0) - 4).attr('y', m.top - 12).attr('text-anchor', W - x(s0) < 200 ? 'end' : 'start')
      .text(`fp32 seed-to-seed spread ${R.fmt2(s0)}–${R.fmt2(s1)} Å`);
    const tip = R.tip(el);
    const TG = ['1RDV', '3K8Y', '2FZI', '6F7R', '5M13'];
    cfgs.forEach((c, i) => {
      const yc = m.top + band * i + band / 2;
      const rs = byCfg.get(c);
      const rejected = R.REJECTED.has(c) || rs[0].commit === 'uncommitted';
      const col = R.REJECTED.has(c) ? 'var(--cds-chart-muted)' : R.c(0);
      svg.append('text').attr('class', R.REJECTED.has(c) ? 'r-muted' : 'r-ink').attr('x', m.left - 8).attr('y', yc).attr('dy', '0.35em')
        .attr('text-anchor', 'end').text(label(c));
      svg.append('line').attr('x1', m.left).attr('x2', W - m.right).attr('y1', yc).attr('y2', yc).style('stroke', 'var(--cds-chart-grid)');
      rs.forEach((r) => {
        const d = Math.max(FLOOR, +r.abs_d_ca_A);
        const yy = yc + (TG.indexOf(r.target) - 2) * 3;
        svg.append('circle').attr('cx', x(d)).attr('cy', yy).attr('r', 4).style('fill', col).style('opacity', 0.85)
          .style('stroke', 'var(--color-panel)').attr('stroke-width', 1.5);
      });
      const mx = d3.max(rs, (r) => +r.abs_d_ca_A);
      if (!narrow) {
        svg.append('text').attr('class', 'r-muted r-num').attr('x', W - m.right + 8).attr('y', yc).attr('dy', '0.35em')
          .text(`max ${mx < 1e-4 ? d3.format('.0e')(Math.max(mx, 1e-6)) : d3.format('.4f')(mx)}`);
      }
      svg.append('rect').attr('x', 0).attr('y', yc - band / 2).attr('width', W).attr('height', band).style('fill', 'transparent')
        .on('pointermove', (ev) => {
          const worst = rs.reduce((a, b) => (+b.abs_d_ca_A > +a.abs_d_ca_A ? b : a));
          const ligs = rs.filter((r) => r.abs_d_lig_A !== '').map((r) => +r.abs_d_lig_A);
          tip.show(ev, [
            [`${c} · ${PREC_SHORT(rs[0].precision)}`], [`commit ${rs[0].commit} · ${rs.length} runs`, 'r-tip-sub'],
            [`Largest |ΔCα|: ${d3.format('.4f')(+worst.abs_d_ca_A)} Å (${worst.target} seed ${worst.seed}: ${R.fmt2(+worst.ca_A)} vs fp32 ${R.fmt2(+worst.fp32_ca_A)} Å)`],
            [ligs.length ? `Largest |Δligand RMSD|: ${d3.format('.4f')(d3.max(ligs))} Å` : 'No ligand on these targets'],
            [rejected && R.REJECTED.has(c) ? 'Rejected configuration, shown as a control' : 'Median |ΔCα| ' + d3.format('.1e')(d3.median(rs, (r) => +r.abs_d_ca_A)) + ' Å', 'r-tip-sub'],
          ]);
        })
        .on('pointerleave', () => tip.hide());
    });
  });

  // ---------------- kernel error dumbbell ----------------
  dash.draw('kernels', (el) => {
    if (R.pending(el, ['kernels'])) return;
    R.ready(el);
    const rows = dash.data('kernels').data;
    const W = Math.max(300, el.clientWidth);
    const svg = R.svg(el, W, 10, '');
    const label = (r) => `${r.kernel}`;
    const lw = Math.min(W * 0.42, d3.max(rows, (r) => R.textWidth(svg, label(r), 'r-ink')) + 10);
    const m = { top: 30, right: 20, bottom: 34, left: lw };
    const band = 44;
    const H = m.top + band * rows.length + m.bottom;
    svg.attr('height', H).attr('viewBox', `0 0 ${W} ${H}`)
      .attr('aria-label', 'Kernel relative error before and after each change, log scale');
    const x = d3.scaleLog().domain([1e-7, 3e-3]).range([m.left, W - m.right]);
    svg.append('g').attr('transform', `translate(0,${H - m.bottom})`)
      .call(d3.axisBottom(x).tickValues([1e-7, 1e-6, 1e-5, 1e-4, 1e-3]).tickFormat(d3.format('.0e')).tickSize(-(H - m.top - m.bottom)))
      .call((g) => g.select('.domain').remove());
    [[1e-7, 3e-6, 'fp32 level'], [1e-4, 1.5e-3, 'fp16 level']].forEach(([a, b, t]) => {
      svg.append('rect').attr('x', x(a)).attr('y', m.top - 6).attr('width', x(b) - x(a)).attr('height', H - m.top - m.bottom + 6)
        .style('fill', 'var(--cds-chart-reference)').style('opacity', 0.12);
      svg.append('text').attr('class', 'r-muted').attr('x', (x(a) + x(b)) / 2).attr('y', m.top - 12).attr('text-anchor', 'middle').text(t);
    });
    const tip = R.tip(el);
    rows.forEach((r, i) => {
      const yc = m.top + band * i + band / 2;
      const b = +r.before_hi, a = +r.after_hi;  // plotted at the largest error measured
      svg.append('text').attr('class', 'r-ink').attr('x', m.left - 8).attr('y', yc - 6).attr('text-anchor', 'end').text(label(r));
      svg.append('text').attr('class', 'r-muted').attr('x', m.left - 8).attr('y', yc + 9).attr('text-anchor', 'end').text(`${r.commit} · ${r.mode}`);
      const yb = yc - 5, ya = yc + 5;
      svg.append('line').attr('x1', x(+r.before_lo)).attr('x2', x(+r.before_hi)).attr('y1', yb).attr('y2', yb)
        .style('stroke', 'var(--cds-chart-muted)').attr('stroke-width', 2);
      svg.append('line').attr('x1', x(+r.after_lo)).attr('x2', x(+r.after_hi)).attr('y1', ya).attr('y2', ya)
        .style('stroke', R.c(0)).attr('stroke-width', 2);
      svg.append('circle').attr('cx', x(b)).attr('cy', yb).attr('r', 5).style('fill', 'var(--color-panel)')
        .style('stroke', 'var(--cds-chart-muted)').attr('stroke-width', 2);
      svg.append('circle').attr('cx', x(a)).attr('cy', ya).attr('r', 5).style('fill', R.c(0))
        .style('stroke', 'var(--color-panel)').attr('stroke-width', 1.5);
      svg.append('rect').attr('x', 0).attr('y', yc - band / 2).attr('width', W).attr('height', band).style('fill', 'transparent')
        .on('pointermove', (ev) => tip.show(ev, [
          [`${r.kernel} (${r.commit})`], [`${r.mode} · reference: ${r.reference}`, 'r-tip-sub'],
          [`Before, ${r.before_kernel}: ` + (r.before_lo === r.before_hi ? d3.format('.2e')(b) : `${d3.format('.2e')(+r.before_lo)}–${d3.format('.2e')(b)}`)],
          [`After, ${r.after_kernel}: ` + (r.after_lo === r.after_hi ? d3.format('.2e')(a) : `${d3.format('.2e')(+r.after_lo)}–${d3.format('.2e')(a)}`)],
          [`Shapes: ${r.note}`, 'r-tip-sub'],
        ]))
        .on('pointerleave', () => tip.hide());
    });
  });

  // ---------------- commit ledger ----------------
  const BADGE = {
    'byte-identical': ['r-badge-ok', '✓', 'byte-identical'],
    'fp32-accurate': ['r-badge-ok', '✓', 'fp32-accurate'],
    validated: ['r-badge-ok', '✓', 'validated'],
    'labelled reduced precision': ['r-badge-warn', '◐', 'labelled reduced precision'],
    'in validation': ['r-badge-warn', '…', 'in validation'],
    rejected: ['r-badge-bad', '✕', 'rejected'],
    reverted: ['r-badge-muted', '↺', 'reverted'],
  };
  dash.draw('ledger', (tb) => {
    const d = dash.data('commits');
    tb.replaceChildren();
    if (d.status !== 'ok') {
      if (d.status === 'error') {
        const tr = document.createElement('tr'), td = document.createElement('td');
        td.colSpan = 8;
        td.className = 'r-fail';
        td.textContent = 'The commit ledger could not load.';
        tr.append(td);
        tb.append(tr);
      }
      return;
    }
    d.data.forEach((r) => {
      const tr = document.createElement('tr');
      const cells = [r.order, r.commits, r.area, r.change, r.why_faster, null, r.accuracy_evidence, r.measured_effect];
      cells.forEach((v, i) => {
        const td = document.createElement('td');
        if (i === 5) {
          const [cls, icon, text] = BADGE[r.accuracy] || ['r-badge-muted', '·', r.accuracy];
          const s = document.createElement('span');
          s.className = 'r-badge ' + cls;
          s.textContent = `${icon} ${text}`;
          td.append(s);
        } else if (i === 1) {
          const c = document.createElement('code');
          c.textContent = v;
          td.append(c);
        } else td.textContent = v;
        if (i === 0) td.className = 'r-num';
        tr.append(td);
      });
      tb.append(tr);
    });
  });
})();
