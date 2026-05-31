/* ============================================================
   Homecrowd — Pulse map (Deck.gl HeatmapLayer + MapLibre)
   FLAT top-down "zone heating": warmer = more congestion.
   ============================================================ */
(function () {
  const H = window.HOMECROWD;
  let deckInstance = null;

  // warm ramp, low → high (cool mint → hot coral)
  const HEAT_RANGE = [
    [151, 218, 187],
    [183, 224, 150],
    [253, 199, 91],
    [253, 147, 123],
    [243, 112, 79],
    [214, 74, 46],
  ];

  function hexToRgb(c) { const m = c.replace('#', '').match(/\w\w/g).map(h => parseInt(h, 16)); return [m[0], m[1], m[2]]; }

  function renderCongestionMap(forecast) {
    const el = document.getElementById('map');
    if (!el || typeof deck === 'undefined') return;
    if (deckInstance) { try { deckInstance.finalize(); } catch (e) {} deckInstance = null; }
    el.querySelectorAll('canvas, .maplibregl-map').forEach(n => n.remove());

    const biz = forecast.biz;
    const points = H.congestionPoints(biz);
    const evs = H.eventsForBusiness(biz);

    const heat = new deck.HeatmapLayer({
      id: 'heat',
      data: points,
      getPosition: d => [d[0], d[1]],
      getWeight: d => d[2],
      radiusPixels: 58,
      intensity: 1.15,
      threshold: 0.04,
      colorRange: HEAT_RANGE,
      opacity: 0.72,
      aggregation: 'SUM',
    });

    // event venue markers (flat, on top of the heat)
    const venues = new deck.ScatterplotLayer({
      id: 'venues',
      data: evs,
      getPosition: d => [d.lng, d.lat],
      getRadius: d => 6 + Math.min(8, Math.max(0, d.lift) / 8),
      radiusUnits: 'pixels',
      getFillColor: d => { const c = hexToRgb(H.EVENT_TYPES[d.type].color); return [c[0], c[1], c[2], 255]; },
      getLineColor: [255, 255, 255], lineWidthMinPixels: 2.5, stroked: true,
      radiusMinPixels: 5, pickable: true,
    });

    // the business itself — a distinct ringed dot
    const me = new deck.ScatterplotLayer({
      id: 'me',
      data: [biz],
      getPosition: d => [d.lng, d.lat],
      getRadius: 11, radiusUnits: 'pixels',
      getFillColor: [255, 255, 255], getLineColor: [243, 112, 79],
      lineWidthMinPixels: 4.5, stroked: true, filled: true, pickable: true,
    });

    deckInstance = new deck.DeckGL({
      container: 'map',
      map: maplibregl,
      mapStyle: 'https://basemaps.cartocdn.com/gl/positron-gl-style/style.json',
      initialViewState: {
        longitude: biz.lng, latitude: biz.lat, zoom: 12.5, pitch: 0, bearing: 0,
      },
      controller: { dragRotate: false, touchRotate: false },
      layers: [heat, venues, me],
      getTooltip: ({ object, layer }) => {
        if (!object) return null;
        if (layer && layer.id === 'me') return { html: `<b>${object.name}</b><br/>${object.area}`, style: tipStyle() };
        if (object.name) {
          const t = H.EVENT_TYPES[object.type];
          return { html: `<b>${object.name}</b><br/>${t.label} · ${object.venue}<br/>~${object.attendance.toLocaleString()} attending`, style: tipStyle() };
        }
        return null;
      },
    });
  }

  function tipStyle() {
    return {
      background: '#fff', color: '#2B2B2B', fontFamily: "'Poppins',sans-serif",
      fontSize: '12px', padding: '8px 11px', borderRadius: '10px',
      boxShadow: '0 8px 24px rgba(43,43,43,0.16)', border: '1px solid #ECEBE7', lineHeight: '1.5',
    };
  }

  window.renderCongestionMap = renderCongestionMap;
})();
