/* ============================================================
   Homecrowd — Signal charts (Chart.js)
   Revenue forecast timeline + Business DNA radar.
   ============================================================ */
(function () {
  const H = window.HOMECROWD;
  const C = {
    coral: '#FD937B', coralDeep: '#F3704F', yellow: '#FDC75B',
    mint: '#97DABB', mintDeep: '#5FB893', peri: '#98B7ED', periDeep: '#6E93D8',
    ink: '#2B2B2B', muted: '#8A8A8A', line: '#ECEBE7',
  };
  Chart.defaults.font.family = "'Poppins', sans-serif";
  Chart.defaults.color = C.muted;
  Chart.defaults.animation = false; // paint immediately (rAF is throttled in some embeds)

  let fcChart = null, dnaChart = null;

  // vertical event-marker lines plugin
  const eventLines = {
    id: 'eventLines',
    afterDatasetsDraw(chart, _args, opts) {
      const marks = opts.marks || [];
      const { ctx, chartArea, scales } = chart;
      marks.forEach(m => {
        const x = scales.x.getPixelForValue(m.i);
        ctx.save();
        ctx.beginPath();
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 2;
        ctx.strokeStyle = m.color;
        ctx.moveTo(x, chartArea.top);
        ctx.lineTo(x, chartArea.bottom);
        ctx.stroke();
        // dot at top
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.arc(x, chartArea.top + 2, 4, 0, Math.PI * 2);
        ctx.fillStyle = m.color;
        ctx.fill();
        ctx.restore();
      });
    }
  };

  function renderForecastChart(forecast) {
    const el = document.getElementById('forecast-chart');
    if (!el) return;
    const days = forecast.days;
    const labels = days.map(d => d.date.toLocaleDateString('en-CA', { month: 'short', day: 'numeric' }));
    const base = days.map(d => Math.round(forecast.biz.baseRev * (1 + (d.weekend ? 6 : 0) / 100)));
    const fc = days.map(d => d.revenue);
    const band = days.map((d, i) => Math.round(fc[i] * (1 + 0.08 + (d.lift > 20 ? 0.04 : 0))));
    const bandLo = days.map((d, i) => Math.round(fc[i] * (1 - 0.07)));
    const marks = days.filter(d => d.headline).map(d => ({
      i: d.i, color: H.EVENT_TYPES[d.headline.type].color
    }));

    if (fcChart) fcChart.destroy();
    fcChart = new Chart(el, {
      type: 'line',
      data: {
        labels,
        datasets: [
          { label: 'band-lo', data: bandLo, borderColor: 'transparent', pointRadius: 0, fill: false, order: 5 },
          { label: 'Confidence band', data: band, borderColor: 'transparent', backgroundColor: 'rgba(151,218,187,0.22)', pointRadius: 0, fill: '-1', order: 5 },
          { label: 'Generic city baseline', data: base, borderColor: '#C9C8C3', borderDash: [6, 5], borderWidth: 1.5, pointRadius: 0, tension: .35, fill: false, order: 2 },
          {
            label: 'Your forecast', data: fc, borderColor: C.coralDeep, borderWidth: 3,
            pointBackgroundColor: '#fff', pointBorderColor: C.coralDeep, pointBorderWidth: 2,
            pointRadius: days.map(d => d.headline ? 5 : 0), pointHoverRadius: 6,
            tension: .35, fill: false, order: 1,
            backgroundColor: (ctx) => {
              const a = ctx.chart.ctx.createLinearGradient(0, 0, 0, 260);
              a.addColorStop(0, 'rgba(253,147,123,0.20)'); a.addColorStop(1, 'rgba(253,147,123,0)');
              return a;
            },
          },
        ]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { display: false },
          eventLines: { marks },
          tooltip: {
            backgroundColor: '#fff', titleColor: C.ink, bodyColor: C.ink, borderColor: C.line, borderWidth: 1,
            padding: 12, cornerRadius: 12, displayColors: false, titleFont: { weight: '600' },
            filter: (it) => it.dataset.label === 'Your forecast' || it.dataset.label === 'Generic city baseline',
            callbacks: {
              label: (it) => `${it.dataset.label === 'Your forecast' ? 'Your forecast' : 'City baseline'}: $${it.formattedValue}`,
              afterBody: (items) => {
                const d = days[items[0].dataIndex];
                return d.headline ? '\n' + d.headline.name + '  (' + (d.lift > 0 ? '+' : '') + d.lift + '%)' : '';
              }
            }
          }
        },
        scales: {
          x: { grid: { display: false }, ticks: { maxRotation: 0, autoSkipPadding: 14, font: { size: 11 } } },
          y: {
            grid: { color: C.line }, border: { display: false },
            ticks: { callback: v => '$' + (v / 1000).toFixed(1) + 'k', font: { size: 11 }, maxTicksLimit: 5 }
          }
        }
      },
      plugins: [eventLines]
    });
  }

  function renderDNARadar(forecast) {
    const el = document.getElementById('dna-chart');
    if (!el) return;
    if (dnaChart) dnaChart.destroy();
    dnaChart = new Chart(el, {
      type: 'radar',
      data: {
        labels: H.DNA_AXES,
        datasets: [
          {
            label: 'City average', data: H.CITY_DNA,
            borderColor: 'rgba(152,183,237,0.7)', backgroundColor: 'rgba(152,183,237,0.14)',
            borderWidth: 1.5, borderDash: [5, 4], pointRadius: 0,
          },
          {
            label: forecast.biz.name, data: forecast.biz.dna,
            borderColor: C.mintDeep, backgroundColor: 'rgba(151,218,187,0.30)',
            borderWidth: 2.5, pointBackgroundColor: C.mintDeep, pointRadius: 3, pointHoverRadius: 5,
          },
        ]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: {
          legend: { position: 'bottom', labels: { boxWidth: 10, boxHeight: 10, usePointStyle: true, padding: 16, font: { size: 12 } } },
          tooltip: {
            backgroundColor: '#fff', titleColor: C.ink, bodyColor: C.ink, borderColor: C.line, borderWidth: 1,
            padding: 10, cornerRadius: 10, displayColors: true,
          }
        },
        scales: {
          r: {
            min: 0, max: 100,
            grid: { color: C.line }, angleLines: { color: C.line },
            ticks: { display: false, stepSize: 25 },
            pointLabels: { color: C.ink, font: { size: 11.5, weight: '500' } }
          }
        }
      }
    });
  }

  window.renderForecastChart = renderForecastChart;
  window.renderDNARadar = renderDNARadar;
})();
