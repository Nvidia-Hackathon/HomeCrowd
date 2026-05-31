/* ============================================================
   Homecrowd — Dashboard orchestration
   Business selector, Pulse event list/detail, Cue ops brief
   + marketing phone mockups. Calls the render modules.
   ============================================================ */
(function () {
  const H = window.HOMECROWD;
  let current = H.BUSINESSES[0];
  let forecast = null;

  // ---- per-business Cue content (ops brief + marketing) -------------------
  const CUE = {
    'cafe-ronces': {
      target: 'e3',
      window: 'Fri–Sun · Polish Festival weekend',
      staffing: [
        { shift: 'Morning · 6:30–11', plan: '3 baristas', delta: '+1' },
        { shift: 'Midday · 11–4', plan: '4 on floor', delta: '+2' },
        { shift: 'Evening · 4–8', plan: '2 baristas', delta: 'open late' },
      ],
      inventory: [
        { item: 'Pastéis de nata & croissants', qty: '220 units', delta: '+80' },
        { item: 'Oat milk', qty: '18 L', delta: '+6 L' },
        { item: 'Cold brew', qty: '40 L', delta: '+15 L' },
      ],
      hours: 'Open 30 min early (6:30 AM), extend close to 8 PM Sat & Sun.',
      lang: { name: 'Portuguese', pct: 34 },
      handle: 'caferoncesvalles',
      caption: 'Bom dia, Roncesvalles! 🌿 Este fim de semana é o Festival Polaco — venha tomar um café e um pastel de nata connosco. Bar de espresso na calçada a partir das 8h!',
      tags: '#Roncesvalles #FestivalPolaco #CaféLocal',
      generic: 'We\u2019re open this weekend! Come grab a coffee. ☕ #coffee #cafe #toronto',
    },
    'liberty-brew': {
      target: 'e2',
      window: 'Game day · Blue Jays vs. Yankees',
      staffing: [
        { shift: 'Afternoon · 2–5', plan: '4 on floor', delta: '+1' },
        { shift: 'Pre-game · 5–7', plan: '7 on floor', delta: '+3' },
        { shift: 'Late · 9–12', plan: '5 on floor', delta: '+1' },
      ],
      inventory: [
        { item: 'Draught kegs', qty: '14 kegs', delta: '+5' },
        { item: 'Wings & sharers', qty: '60 orders prep', delta: '+25' },
        { item: 'Canned cocktails', qty: '8 cases', delta: '+3' },
      ],
      hours: 'Open the patio by 2 PM; hold kitchen open to 11:30 PM.',
      lang: { name: 'English', pct: 71 },
      handle: 'libertybrewhouse',
      caption: 'First pitch, first pint. 🍻 Jays vs. Yankees on every screen tonight — patio\u2019s open, kitchen\u2019s firing. Beat the post-game rush, get here for 5.',
      tags: '#LibertyVillage #BlueJays #GameDay',
      generic: 'Open tonight! Come watch the game. 🍺 #beer #pub #toronto',
    },
    'leslie-bake': {
      target: 'e3',
      window: 'Weekend · cultural spillover',
      staffing: [
        { shift: 'Early · 6–9', plan: '3 bakers', delta: '+1' },
        { shift: 'Rush · 9–1', plan: '4 on floor', delta: '+1' },
        { shift: 'Afternoon · 1–5', plan: '2 on floor', delta: '—' },
      ],
      inventory: [
        { item: 'Sourdough loaves', qty: '90 loaves', delta: '+30' },
        { item: 'Pastry trays', qty: '14 trays', delta: '+4' },
        { item: 'Celebration cakes', qty: '8 pre-orders', delta: '+5' },
      ],
      hours: 'Pre-bake the night before; open at 6 AM for the morning rush.',
      lang: { name: 'English', pct: 64 },
      handle: 'leslievillebakehouse',
      caption: 'Fresh out of the oven this weekend. 🥐 Extra sourdough, extra pastries, extra everything — get here early before it\u2019s gone.',
      tags: '#Leslieville #FreshBaked #WeekendTreats',
      generic: 'Fresh bread today! Come visit. 🍞 #bakery #bread #toronto',
    },
  };

  // ---- Pulse: event list --------------------------------------------------
  function renderEventList() {
    const list = document.getElementById('event-list');
    if (!list) return;
    list.innerHTML = '';
    forecast.events.slice().sort((a, b) => a.day - b.day).forEach(ev => {
      const t = H.EVENT_TYPES[ev.type];
      const date = new Date(H.DEMO_TODAY); date.setDate(date.getDate() + ev.day);
      const row = document.createElement('button');
      row.className = 'ev-row';
      row.innerHTML = `
        <div class="ev-date"><span>${date.toLocaleDateString('en-CA', { month: 'short' })}</span><b>${date.getDate()}</b></div>
        <div class="ev-main">
          <div class="ev-name">${ev.name}</div>
          <div class="ev-meta"><span class="pill ${t.chip}"><span class="dot" style="background:${t.color}"></span>${t.label}</span><span class="ev-venue">${ev.venue}</span></div>
        </div>
        <div class="ev-lift ${ev.lift < 0 ? 'down' : ''}">${ev.lift > 0 ? '+' : ''}${ev.lift}%</div>`;
      row.addEventListener('click', () => { renderEventDetail(ev); markActive(list, row); });
      list.appendChild(row);
    });
  }

  function markActive(list, row) {
    list.querySelectorAll('.ev-row').forEach(r => r.classList.remove('active'));
    row.classList.add('active');
  }

  // ---- Pulse: event detail card ------------------------------------------
  function renderEventDetail(ev) {
    const box = document.getElementById('event-detail');
    if (!box) return;
    const t = H.EVENT_TYPES[ev.type];
    const date = new Date(H.DEMO_TODAY); date.setDate(date.getDate() + ev.day);
    box.innerHTML = `
      <div class="ed-head">
        <span class="pill ${t.chip}"><span class="dot" style="background:${t.color}"></span>${t.label}</span>
        <span class="ed-date">${date.toLocaleDateString('en-CA', { weekday: 'short', month: 'short', day: 'numeric' })}</span>
      </div>
      <h4 class="ed-name">${ev.name}</h4>
      <div class="ed-venue">${ev.venue}</div>
      <div class="ed-stats">
        <div class="ed-stat"><span class="ed-k">Demand radius</span><b>${(ev.radius / 1000).toFixed(1)} km</b><span class="ed-bar"><i style="width:${Math.min(100, ev.radius / 18)}%;background:var(--periwinkle)"></i></span></div>
        <div class="ed-stat"><span class="ed-k">Mobility score</span><b>${ev.mobility}<small>/100</small></b><span class="ed-bar"><i style="width:${ev.mobility}%;background:var(--mint-deep)"></i></span></div>
      </div>
      <div class="ed-flags">
        <span class="ed-flag ${ev.opportunity ? 'on opp' : 'off'}">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 13l3 3 7-7"/></svg>Opportunity</span>
        <span class="ed-flag ${ev.disruption ? 'on dis' : 'off'}">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 9v4M12 17h.01M10.3 4l-7 12a2 2 0 0 0 1.7 3h14a2 2 0 0 0 1.7-3l-7-12a2 2 0 0 0-3.4 0Z"/></svg>Disruption</span>
      </div>`;
  }

  // ---- Cue: ops brief -----------------------------------------------------
  function renderOpsBrief() {
    const c = CUE[current.id];
    const box = document.getElementById('ops-brief');
    if (!box) return;
    const staff = c.staffing.map(s => `
      <li class="ob-item"><span class="ob-check"></span>
        <span class="ob-txt">${s.shift} — <b>${s.plan}</b></span>
        <span class="ob-delta">${s.delta}</span></li>`).join('');
    const inv = c.inventory.map(s => `
      <li class="ob-item"><span class="ob-check"></span>
        <span class="ob-txt">${s.item} — <b>${s.qty}</b></span>
        <span class="ob-delta">${s.delta}</span></li>`).join('');
    box.innerHTML = `
      <div class="ob-win"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>${c.window}</div>
      <div class="ob-cols">
        <div class="ob-col">
          <div class="ob-h"><span class="ob-glyph" style="background:var(--peri-soft);color:var(--peri-deep)"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.9"/></svg></span>Staffing</div>
          <ul class="ob-list">${staff}</ul>
        </div>
        <div class="ob-col">
          <div class="ob-h"><span class="ob-glyph" style="background:var(--mint-soft);color:var(--mint-deep)"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 8l-9-5-9 5 9 5 9-5ZM3 8v8l9 5 9-5V8M12 13v8"/></svg></span>Inventory prep</div>
          <ul class="ob-list">${inv}</ul>
        </div>
      </div>
      <div class="ob-hours"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="var(--coral-deep)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="18" rx="3"/><path d="M16 2v4M8 2v4M3 10h18"/></svg><span><b>Hours:</b> ${c.hours}</span></div>`;
  }

  // ---- Cue: marketing phones ---------------------------------------------
  function renderPhones() {
    const c = CUE[current.id];
    const wrap = document.getElementById('phones');
    if (!wrap) return;
    const post = (variant) => {
      const isHC = variant === 'hc';
      const caption = isHC ? c.caption : c.generic;
      const tags = isHC ? `<span class="pp-tags">${c.tags}</span>` : '';
      return `
      <div class="phone ${isHC ? 'phone-hc' : 'phone-generic'}">
        ${isHC ? `<div class="lang-badge"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.5 2.7 2.5 15.3 0 18M12 3c-2.5 2.7-2.5 15.3 0 18"/></svg>${c.lang.name} — top local language ${c.lang.pct}%</div>` : `<div class="lang-badge ghost">Generic AI · English</div>`}
        <div class="phone-frame">
          <div class="phone-notch"></div>
          <div class="phone-screen">
            <div class="pp-top">
              <span class="pp-av" style="background:${isHC ? 'var(--coral)' : '#C9C8C3'}"></span>
              <span class="pp-handle">${isHC ? c.handle : 'yourbusiness'}</span>
              <span class="pp-more">···</span>
            </div>
            <div class="pp-img ${isHC ? '' : 'gray'}">
              <span class="pp-imgtag">${isHC ? '📍 ' + current.area : ''}</span>
            </div>
            <div class="pp-actions"><span>♡</span><span>💬</span><span>↗</span></div>
            <div class="pp-cap"><b>${isHC ? c.handle : 'yourbusiness'}</b> ${caption} ${tags}</div>
          </div>
        </div>
        <div class="phone-label">${isHC ? 'Homecrowd output' : 'Generic AI output'}</div>
      </div>`;
    };
    wrap.innerHTML = post('hc') + post('generic');
  }

  // ---- Business selector --------------------------------------------------
  function buildSelector() {
    const btn = document.getElementById('biz-btn');
    const menu = document.getElementById('biz-menu');
    if (!btn) return;
    menu.innerHTML = H.BUSINESSES.map(b => `
      <button class="biz-opt ${b.id === current.id ? 'sel' : ''}" data-id="${b.id}">
        <span><b>${b.name}</b><small>${b.kind} · ${b.area}</small></span>
        ${b.id === current.id ? '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="var(--coral-deep)" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12l5 5L20 6"/></svg>' : ''}
      </button>`).join('');
    btn.querySelector('.biz-name').textContent = current.name;
    menu.querySelectorAll('.biz-opt').forEach(o => o.addEventListener('click', () => {
      current = H.BUSINESSES.find(b => b.id === o.dataset.id);
      menu.classList.remove('open'); btn.classList.remove('open');
      loadBusiness();
    }));
    btn.addEventListener('click', (e) => { e.stopPropagation(); menu.classList.toggle('open'); btn.classList.toggle('open'); });
    document.addEventListener('click', () => { menu.classList.remove('open'); btn.classList.remove('open'); });
  }

  // ---- context: header date + rail stat chips ----------------------------
  function renderHeaderDate() {
    const el = document.getElementById('ctx-date');
    if (el) el.textContent = H.fmtDate(H.DEMO_TODAY);
  }
  function renderRailStats() {
    const el = document.getElementById('rail-stats');
    if (!el) return;
    const opp = forecast.days.filter(d => d.opportunity).length;
    const peak = forecast.days.reduce((b, d) => d.lift > b.lift ? d : b, forecast.days[0]);
    el.innerHTML = `
      <div class="rail-stat"><div class="rs-k">Events</div><div class="rs-v">${forecast.events.length}</div></div>
      <div class="rail-stat"><div class="rs-k">Opp. days</div><div class="rs-v">${opp}</div></div>
      <div class="rail-stat"><div class="rs-k">Peak lift</div><div class="rs-v" style="color:var(--coral-deep)">+${peak.lift}%</div></div>`;
  }

  // ---- per-tab rendering (lazy: viz only renders while its tab is visible) -
  let activeTab = 'pulse';
  const rendered = {};

  function renderPulse() {
    renderRailStats();
    renderEventList();
    renderEventDetail(forecast.events.find(e => e.id === CUE[current.id].target) || forecast.events[0]);
    window.renderCongestionMap && window.renderCongestionMap(forecast);
  }
  function renderSignal() {
    window.renderForecastChart && window.renderForecastChart(forecast);
    window.renderDNARadar && window.renderDNARadar(forecast);
    window.renderImpactCalendar && window.renderImpactCalendar(forecast);
  }
  function renderCue() {
    renderOpsBrief();
    renderPhones();
  }
  const RENDERERS = { pulse: renderPulse, signal: renderSignal, cue: renderCue };

  function renderTab(name) { RENDERERS[name](); rendered[name] = true; }

  function showTab(name) {
    activeTab = name;
    document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === name));
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === 'tab-' + name));
    // render synchronously — the panel is display:block now and viz containers
    // have fixed heights, so charts/map size correctly. (rAF is throttled when
    // the tab isn't focused, so we don't depend on it.)
    if (!rendered[name]) renderTab(name);
  }

  function initTabs() {
    document.querySelectorAll('.tab').forEach(t => t.addEventListener('click', () => showTab(t.dataset.tab)));
  }

  // ---- load a business ----------------------------------------------------
  function loadBusiness() {
    forecast = H.buildForecast(current);
    document.getElementById('biz-btn').querySelector('.biz-name').textContent = current.name;
    document.querySelectorAll('#biz-menu .biz-opt').forEach(o => o.classList.toggle('sel', o.dataset.id === current.id));
    renderHeaderDate();
    Object.keys(rendered).forEach(k => delete rendered[k]); // all tabs stale
    renderTab(activeTab);                                   // re-render the visible one now
  }

  window.addEventListener('DOMContentLoaded', () => {
    buildSelector();
    initTabs();
    // set initial active tab classes (no render yet — loadBusiness does it)
    document.querySelector('.tab[data-tab="pulse"]').classList.add('active');
    document.getElementById('tab-pulse').classList.add('active');
    loadBusiness();
  });
})();
