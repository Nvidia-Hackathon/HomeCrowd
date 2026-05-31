/* ============================================================
   Homecrowd — 14-Day Revenue Impact Calendar  ★ net-new
   GitHub-contribution-style heatmap, 2 rows × 7 cells.
   Exposes renderImpactCalendar(forecast) for the pipeline.
   ============================================================ */
(function () {
  const H = window.HOMECROWD;

  // event-type mini icons (12px)
  const ICONS = {
    sporting: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 4h12v3a6 6 0 0 1-12 0Z"/><path d="M6 5H3v2a3 3 0 0 0 3 3M18 5h3v2a3 3 0 0 1-3 3M9 19h6M10 14v5M14 14v5"/></svg>',
    cultural: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20l5-12 6 6-11 6ZM14 6l1.5-3M18 8l3-1M17 12l3 1"/></svg>',
    film:     '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 8h18v11H3zM3 8l3-4h12l-3 4M8 4l-3 4M14 4l-3 4"/></svg>',
    closure:  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 4h6l3 16H6zM8 10h8M7 15h10"/></svg>',
  };

  // Homecrowd ramp: baseline → mint, elevated → yellow, strong → coral, peak → deep coral
  function liftStyle(day) {
    const l = day.lift;
    if (l < 0)  return { bg: '#F1F0EC', fg: '#8A8A8A', ring: '#E2E1DC' };      // disruption / down
    if (l < 8)  return { bg: 'var(--mint-soft)',  fg: '#3f8c68', ring: 'var(--mint)' };
    if (l < 20) return { bg: 'var(--yellow-soft)', fg: '#a8770f', ring: 'var(--yellow)' };
    if (l < 45) return { bg: '#FDD9CC', fg: '#c1543a', ring: 'var(--coral)' };
    return { bg: '#FCBCA6', fg: '#a8442b', ring: 'var(--coral-deep)' };         // peak
  }

  function liftLabel(l) { return (l > 0 ? '+' : '') + l + '%'; }

  let CURRENT = null;
  let selected = null;

  function renderImpactCalendar(forecast) {
    CURRENT = forecast;
    const grid = document.getElementById('impact-calendar');
    const detail = document.getElementById('impact-detail');
    if (!grid) return;
    grid.innerHTML = '';
    detail.innerHTML = '';
    detail.classList.remove('open');
    selected = null;

    forecast.days.forEach((day, idx) => {
      const s = liftStyle(day);
      const cell = document.createElement('button');
      cell.className = 'cal-cell';
      cell.style.setProperty('--cell-bg', s.bg);
      cell.style.setProperty('--cell-fg', s.fg);
      cell.style.setProperty('--cell-ring', s.ring);
      if (day.disruption) cell.classList.add('disrupt');
      if (day.headline && day.lift >= 45) cell.classList.add('peak');
      cell.style.animationDelay = (idx * 55) + 'ms';

      const dow = day.date.toLocaleDateString('en-CA', { weekday: 'short' });
      const dnum = day.date.getDate();
      cell.innerHTML = `
        <span class="cal-dow">${dow}</span>
        <span class="cal-date">${dnum}</span>
        <span class="cal-lift">${liftLabel(day.lift)}</span>
        ${day.headline ? `<span class="cal-evchip" title="${H.EVENT_TYPES[day.headline.type].label}">${ICONS[day.headline.type]}</span>` : ''}
      `;
      cell.addEventListener('click', () => select(idx, cell));
      grid.appendChild(cell);
    });

    // safety net: if CSS animation is frozen/disabled, force cells visible
    setTimeout(() => {
      grid.querySelectorAll('.cal-cell').forEach(c => {
        if (parseFloat(getComputedStyle(c).opacity) < 0.9) { c.style.animation = 'none'; c.style.opacity = '1'; c.style.transform = 'none'; }
      });
    }, 14 * 55 + 700);

    // auto-open the peak day to make the demo pop
    const peakIdx = forecast.days.reduce((best, d, i, arr) => d.lift > arr[best].lift ? i : best, 0);
    setTimeout(() => {
      const cells = grid.querySelectorAll('.cal-cell');
      if (cells[peakIdx]) select(peakIdx, cells[peakIdx]);
    }, 14 * 55 + 250);
  }

  function select(idx, cell) {
    const grid = document.getElementById('impact-calendar');
    grid.querySelectorAll('.cal-cell').forEach(c => c.classList.remove('sel'));
    cell.classList.add('sel');
    selected = idx;
    renderDetail(CURRENT.days[idx]);
  }

  function renderDetail(day) {
    const detail = document.getElementById('impact-detail');
    const dateStr = day.date.toLocaleDateString('en-CA', { weekday: 'long', month: 'long', day: 'numeric' });
    const ev = day.headline;
    const s = liftStyle(day);

    if (!ev) {
      detail.innerHTML = `
        <div class="det-top">
          <div>
            <div class="det-date">${dateStr}</div>
            <div class="det-name">No major event nearby</div>
          </div>
          <div class="det-lift" style="background:${s.bg};color:${s.fg}">${liftLabel(day.lift)}</div>
        </div>
        <p class="det-quiet">${day.weekend ? 'A normal weekend — modest walk-in lift expected.' : 'A typical trading day. Run your standard plan.'}</p>`;
      openDetail(detail);
      return;
    }

    const t = H.EVENT_TYPES[ev.type];
    detail.innerHTML = `
      <div class="det-top">
        <div>
          <div class="det-date">${dateStr}</div>
          <div class="det-name">${ev.name}</div>
          <span class="pill ${t.chip}" style="margin-top:8px"><span class="dot" style="background:${t.color}"></span>${t.label} · ${ev.venue}</span>
        </div>
        <div class="det-lift" style="background:${s.bg};color:${s.fg}">${liftLabel(day.lift)}<small>rev. lift</small></div>
      </div>
      <div class="det-grid">
        <div class="det-stat"><span class="det-k">Peak hours</span><span class="det-v">${ev.peak}</span></div>
        <div class="det-stat"><span class="det-k">Customer-mix shift</span><span class="det-v">${ev.mix}</span></div>
        ${day.disruption ? `<div class="det-stat"><span class="det-k">Flag</span><span class="det-v" style="color:var(--coral-deep)">Disruption — plan access</span></div>` : ''}
      </div>
      <div class="det-rec">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--coral-deep)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6M10 22h4M12 2a7 7 0 0 0-4 12.7c.6.5 1 1.3 1 2.1V18h6v-1.2c0-.8.4-1.6 1-2.1A7 7 0 0 0 12 2Z"/></svg>
        <span>${ev.rec}</span>
      </div>`;
    openDetail(detail);
  }

  // open with a safety net: if the max-height transition is frozen/disabled,
  // force the expanded state so the card is never stuck collapsed.
  function openDetail(detail) {
    detail.classList.add('open');
    setTimeout(() => {
      if (detail.getBoundingClientRect().height < 12) {
        detail.style.transition = 'none';
        detail.style.maxHeight = 'none';
        detail.style.opacity = '1';
        detail.style.padding = '18px 20px';
        detail.style.borderColor = 'var(--line)';
        detail.style.background = 'var(--bg)';
        detail.style.boxShadow = 'var(--shadow-xs)';
      }
    }, 480);
  }

  window.renderImpactCalendar = renderImpactCalendar;
})();
