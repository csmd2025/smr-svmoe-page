// Automotive section: CFD ground truth vs AB-UPT baseline vs DA-CA + SVMoE.
// Independent of viewer.js (SMR). Uses a turntable orbit around the vertical
// axis starting from a front three-quarter view — the car is a closed external
// body, so a slow continuous turntable reads better than the SMR tip-and-spin.

(function () {
  const G = vtk.Rendering.Misc.vtkGenericRenderWindow;
  const vtkActor = vtk.Rendering.Core.vtkActor;
  const vtkMapper = vtk.Rendering.Core.vtkMapper;
  const vtkCTF = vtk.Rendering.Core.vtkColorTransferFunction;
  const { vtkXMLPolyDataReader } = vtk.IO.XML;

  const DATASETS = { dml: 'data/car/drivaerml/', dnp: 'data/car/drivaernet/' };
  const base = () => DATASETS[state.ds];
  const COOL_WARM = [
    [0.000, 0.059, 0.059, 0.471], [0.114, 0.231, 0.298, 0.753], [0.227, 0.396, 0.557, 0.847],
    [0.341, 0.643, 0.776, 0.922], [0.455, 0.867, 0.867, 0.867], [0.500, 0.914, 0.835, 0.816],
    [0.568, 0.958, 0.718, 0.659], [0.682, 0.937, 0.522, 0.405], [0.795, 0.847, 0.286, 0.227],
    [0.909, 0.706, 0.055, 0.149], [1.000, 0.404, 0.000, 0.122],
  ];
  const INFERNO = [
    [0.00, 0.001, 0.000, 0.014], [0.20, 0.258, 0.039, 0.406], [0.40, 0.578, 0.148, 0.404],
    [0.60, 0.865, 0.317, 0.226], [0.80, 0.988, 0.645, 0.040], [1.00, 0.988, 1.000, 0.645],
  ];

  const DEFAULT_VIEW = { dml: 'planes', dnp: 'surface' }; // where ours vs baseline differs most
  const state = { ds: 'dml', view: 'planes', right: 'pred', plane: 'side', field: 'u' };
  let meta = null;
  const metas = {};
  const cache = {};
  let vGT, vBase, vOurs;

  async function fetchPoly(file) {
    const name = base() + file;
    if (!cache[name]) {
      cache[name] = fetch(name).then((r) => {
        if (!r.ok) throw new Error(`${name} HTTP ${r.status}`);
        return r.arrayBuffer();
      });
    }
    const buf = await cache[name];
    const reader = vtkXMLPolyDataReader.newInstance();
    reader.parseAsArrayBuffer(buf);
    return reader.getOutputData(0);
  }

  function makeViewer(id) {
    const container = document.getElementById(id);
    const grw = G.newInstance({ background: [0.06, 0.09, 0.15] });
    grw.setContainer(container);
    grw.resize();
    const renderer = grw.getRenderer();
    const rw = grw.getRenderWindow();
    const mk = () => {
      const a = vtkActor.newInstance();
      const m = vtkMapper.newInstance();
      const lut = vtkCTF.newInstance();
      m.setLookupTable(lut);
      m.setUseLookupTableScalarRange(false);
      a.setMapper(m);
      a.getProperty().setAmbient(0.28);
      a.getProperty().setDiffuse(0.72);
      a.getProperty().setSpecular(0.08);
      renderer.addActor(a);
      return { a, m, lut };
    };
    const surf = mk();
    const wake = mk();
    new ResizeObserver(() => grw.resize()).observe(container);
    return { container, grw, renderer, rw, surf, wake };
  }

  function colorBy(layer, poly, name, range, stops) {
    layer.m.setInputData(poly);
    const pd = poly.getPointData();
    pd.setActiveScalars(name);
    const [lo, hi] = range;
    layer.lut.removeAllPoints();
    stops.forEach(([t, r, g, b]) => layer.lut.addRGBPoint(lo + t * (hi - lo), r, g, b));
    layer.m.setScalarRange(lo, hi);
    layer.m.setScalarVisibility(true);
    layer.m.setScalarModeToUsePointData();
    layer.m.setColorModeToMapScalars();
    layer.a.setVisibility(true);
  }

  function solid(layer, poly, rgb) {
    layer.m.setInputData(poly);
    layer.m.setScalarVisibility(false);
    layer.a.getProperty().setColor(...rgb);
    layer.a.setVisibility(true);
  }

  async function paint(v, who) {
    const surf = await fetchPoly('surface.vtp');
    const err = who !== 'gt' && state.right === 'err';
    if (state.view === 'surface') {
      v.wake.a.setVisibility(false);
      if (err) colorBy(v.surf, surf, `cp_err_${who}`, meta.surface_eclim, INFERNO);
      else colorBy(v.surf, surf, `cp_${who}`, meta.surface_clim, COOL_WARM);
    } else if (state.view === 'planes') {
      solid(v.surf, surf, [0.72, 0.74, 0.78]);
      const pl = await fetchPoly('planes.vtp');
      if (err) colorBy(v.wake, pl, `uerr_${who}`, meta.planes3d.eclim, INFERNO);
      else colorBy(v.wake, pl, `u_${who}`, meta.fields.u.clim, COOL_WARM);
    } else {
      solid(v.surf, surf, [0.72, 0.74, 0.78]);
      if (err) {
        // same geometry (GT wake) for both models, colored by each model's velocity error
        colorBy(v.wake, await fetchPoly('wake_gt.vtp'), `uerr_${who}`, meta.wake_eclim, INFERNO);
      } else {
        colorBy(v.wake, await fetchPoly(`wake_${who}.vtp`), 'u_mag', meta.wake_clim, COOL_WARM);
      }
    }
    v.rw.render();
  }

  function stopsCSS(stops) {
    return stops.map(([t, r, g, b]) =>
      `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)}) ${(t * 100).toFixed(1)}%`).join(', ');
  }
  function bar(range, label, stops, cls = '') {
    const [lo, hi] = range;
    const ticks = [];
    for (let i = 0; i <= 6; i++) {
      const t = i / 6;
      ticks.push(`<span style="left:${(t * 100).toFixed(2)}%">${(lo + t * (hi - lo)).toFixed(2)}</span>`);
    }
    return `<div class="cb-item ${cls}"><div class="cb-bar" style="background:linear-gradient(90deg, ${stopsCSS(stops)})"></div>
      <div class="cb-ticks">${ticks.join('')}</div><div class="cb-label">${label}</div></div>`;
  }

  function renderBars() {
    const cb = document.getElementById('car-colorbar');
    let html;
    const err = state.right === 'err';
    let stats;
    if (state.view === 'surface') {
      html = bar(meta.surface_clim, `Surface pressure coefficient Cp${meta.pressure_scale > 1 ? ' (p / p_stagnation)' : ''}${err ? ' — ground truth' : ''}`, COOL_WARM);
      if (err) html += bar(meta.surface_eclim, '|ΔCp| error — same scale for baseline & ours', INFERNO);
      const m = meta.metrics.surface_cp_rel_l2;
      stats = `Surface pressure relative L2 error: baseline ${(100 * m.base).toFixed(2)}% → ours <b>${(100 * m.ours).toFixed(2)}%</b> (<b>−${(100 * (m.base - m.ours) / m.base).toFixed(1)}%</b>)`;
    } else if (state.view === 'planes') {
      html = bar(meta.fields.u.clim, `|U| velocity magnitude [m/s] on the side, top and wake planes${err ? ' — ground truth' : ''}`, COOL_WARM);
      if (err) html += bar(meta.planes3d.eclim, '|ΔU| [m/s] velocity error — same scale for baseline & ours', INFERNO);
      const w = meta.planes3d.err;
      stats = `Mean velocity error on these planes: baseline ${w.base.toFixed(2)} m/s → ours <b>${w.ours.toFixed(2)} m/s</b> (<b>−${(100 * (w.base - w.ours) / w.base).toFixed(1)}%</b>)`;
    } else {
      html = bar(meta.wake_clim, `|U| [m/s] on the wake iso-surface (total-pressure coefficient Cp,t = ${meta.wake_iso_cpt}; U∞ ≈ ${meta.u_inf.toFixed(1)} m/s)${err ? ' — ground truth' : ''}`, COOL_WARM);
      if (err) html += bar(meta.wake_eclim, '|ΔU| [m/s] velocity error on the ground-truth wake surface — same scale for baseline & ours', INFERNO);
      const w = meta.wake_err;
      stats = `Mean velocity error on the wake surface: baseline ${w.base.toFixed(2)} m/s → ours <b>${w.ours.toFixed(2)} m/s</b> (<b>−${(100 * (w.base - w.ours) / w.base).toFixed(1)}%</b>)`;
    }
    cb.classList.toggle('cb-two', err);
    cb.innerHTML = html;
    document.getElementById('car-3d-stats').innerHTML = stats;
    const fd = meta.fields[state.field];
    const pe = meta.planes[state.plane].fields[state.field];
    document.getElementById('car-slice-colorbars').innerHTML = bar(fd.clim, fd.label, COOL_WARM) + (err
      ? bar(pe.eclim, 'Absolute error vs CFD (same scale for every model)', INFERNO) +
        bar([-pe.dclim, pe.dclim], 'Δ error (red = ours closer to CFD)', COOL_WARM, 'baseline')
      : '');
  }

  function renderSlices() {
    const p = state.plane, f = state.field;
    const B = base();
    document.getElementById('car-slice-gt').src = `${B}slices/${p}_${f}_gt.jpg`;
    const err = state.right === 'err';
    document.getElementById('car-slice-ours').src = `${B}slices/${p}_${f}_${err ? 'err_ours' : 'ours'}.jpg`;
    document.getElementById('car-slice-delta').src = `${B}slices/${p}_${f}_delta.jpg`;
    document.getElementById('car-slice-ours-title').textContent = `Ours (DA-CA + SVMoE)${err ? ' · |error|' : ''}`;
    document.getElementById('car-slice-base-title').textContent = `AB-UPT baseline${err ? ' · |error|' : ''}`;
    document.getElementById('car').classList.toggle('err-mode', err);
    document.getElementById('car-slice-base').src = `${B}slices/${p}_${f}_${err ? 'err_base' : 'base'}.jpg`;
    document.getElementById('car-plane-label').textContent = meta.planes[p].label.split('  —  ')[0].replace('y = +0.00 m', 'y = 0 (centerline)');
    const st = meta.planes[p].fields[f];
    const red = 100 * (st.mean_err_base - st.mean_err_ours) / st.mean_err_base;
    document.getElementById('car-slice-stats').innerHTML =
      `Mean absolute error on this plane vs CFD: baseline ${st.mean_err_base.toFixed(3)} → ours <b>${st.mean_err_ours.toFixed(3)}</b> (<b>${red >= 0 ? '−' : '+'}${Math.abs(red).toFixed(1)}%</b>)`;
  }

  // ---- camera: front 3/4 start + turntable around world Z ----
  function frontThreeQuarter(v) {
    v.renderer.resetCamera(v.surf.a.getBounds()); // frame the car, not the (larger) flow planes
    const cam = v.renderer.getActiveCamera();
    const fp = cam.getFocalPoint();
    const pos = cam.getPosition();
    const d = Math.hypot(pos[0] - fp[0], pos[1] - fp[1], pos[2] - fp[2]) * (state.view === 'surface' ? 0.95 : 1.1);
    const dir = [-0.62, -0.68, 0.39]; // car nose points to -x
    const n = Math.hypot(...dir);
    cam.setPosition(fp[0] + d * dir[0] / n, fp[1] + d * dir[1] / n, fp[2] + d * dir[2] / n);
    cam.setViewUp(0, 0, 1);
    v.renderer.resetCameraClippingRange();
  }

  function link(...vs) {
    let busy = false;
    const sync = (src) => {
      if (busy) return;
      busy = true;
      const s = src.renderer.getActiveCamera();
      vs.forEach((dst) => {
        if (dst === src) return;
        const c = dst.renderer.getActiveCamera();
        c.setPosition(...s.getPosition()); c.setFocalPoint(...s.getFocalPoint());
        c.setViewUp(...s.getViewUp()); c.setViewAngle(s.getViewAngle());
        dst.renderer.resetCameraClippingRange(); dst.rw.render();
      });
      busy = false;
    };
    vs.forEach((v) => v.renderer.getActiveCamera().onModified(() => sync(v)));
  }

  let lastUser = -1e9;
  function turntable() {
    const DEG_PER_S = 18; // one revolution every 20 s
    let prev = performance.now();
    const tick = (now) => {
      const dt = now - prev; prev = now;
      if (now - lastUser > 4000 && isVisible(vGT.container)) {
        const cam = vGT.renderer.getActiveCamera();
        const fp = cam.getFocalPoint(), p = cam.getPosition();
        const a = (DEG_PER_S * Math.PI / 180) * dt / 1000, c = Math.cos(a), s = Math.sin(a);
        const rx = p[0] - fp[0], ry = p[1] - fp[1];
        cam.setPosition(fp[0] + c * rx - s * ry, fp[1] + s * rx + c * ry, p[2]);
        cam.setViewUp(0, 0, 1);
        vGT.renderer.resetCameraClippingRange();
        vGT.rw.render();
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
    [vGT, vBase, vOurs].forEach((v) => {
      ['pointerdown', 'wheel', 'pointermove'].forEach((ev) =>
        v.container.addEventListener(ev, (e) => {
          if (ev !== 'pointermove' || e.buttons) lastUser = performance.now();
        }, { passive: true }));
    });
  }
  function isVisible(el) {
    const r = el.getBoundingClientRect();
    return r.bottom > 0 && r.top < (window.innerHeight || 1e4);
  }

  function wire(groupId, key, after) {
    const g = document.getElementById(groupId);
    g.querySelectorAll('button').forEach((btn) => btn.addEventListener('click', async () => {
      if (btn.disabled || btn.classList.contains('active')) return;
      g.querySelectorAll('button').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state[key] = btn.dataset[key];
      await after();
    }));
  }

  async function refresh3D() {
    await Promise.all([paint(vGT, 'gt'), paint(vBase, 'base'), paint(vOurs, 'ours')]);
    renderBars();
  }

  function fillMetrics() {
    const m = meta.metrics;
    const pct = (o, b) => `${(100 * (b - o) / b).toFixed(1)}%`;
    const rows = [
      ['Surface pressure Cp', m.surface_cp_rel_l2],
      ['Wall shear stress', m.surface_wss_rel_l2],
      ['Volume velocity U', m.volume_u_rel_l2],
      ['Volume pressure', m.volume_cp_rel_l2],
    ];
    document.getElementById('car-metrics').innerHTML = rows.map(([n, v]) =>
      `<tr><td>${n}</td><td>${(100 * v.base).toFixed(2)}%</td><td><b>${(100 * v.ours).toFixed(2)}%</b></td>
       <td class="${v.ours < v.base ? 'gain' : 'loss'}">${v.ours < v.base ? '−' : '+'}${pct(v.ours, v.base).replace('-', '')}</td></tr>`).join('');
  }

  async function loadMeta() {
    if (!metas[state.ds]) metas[state.ds] = await (await fetch(base() + 'car_meta.json')).json();
    meta = metas[state.ds];
    document.querySelectorAll('.car-run').forEach((el) => { el.textContent = meta.label; });
    const FIG = {
      dml: ['data/car/thesis_field_comparison.jpg', 'Field comparison on DrivAerML (from the thesis defense): surface pressure, wall shear stress, and centre-plane pressure / velocity for ground truth, baseline, and ours, with absolute-error maps.'],
      dnp: ['data/car/thesis_ood_comparison.jpg', 'Out-of-distribution comparison on DrivAerNet++ (from the thesis defense): ground truth, baseline, and ours with absolute-error maps on held-out body types.'],
    }[state.ds];
    document.getElementById('car-thesis-img').src = FIG[0];
    document.getElementById('car-thesis-cap').textContent = FIG[1];
  }

  function setActive(groupId, key, val) {
    state[key] = val;
    document.querySelectorAll(`#${groupId} button`).forEach((b) => b.classList.toggle('active', b.dataset[key] === val));
  }

  async function switchDataset() {
    setActive('carViewBtns', 'view', DEFAULT_VIEW[state.ds]);
    await loadMeta();
    fillMetrics();
    renderSlices();
    await refresh3D();
    frontThreeQuarter(vGT);
    vGT.rw.render();
  }

  window.addEventListener('DOMContentLoaded', async () => {
    if (typeof vtk === 'undefined' || !document.getElementById('car-viewer-gt')) return;
    const qds = (location.search.match(/[?&]ds=(dml|dnp)/) || [])[1];
    if (qds) setActive('carDsBtns', 'ds', qds);
    setActive('carViewBtns', 'view', DEFAULT_VIEW[state.ds]);
    const qv = (location.search.match(/[?&]view=(surface|planes|wake)/) || [])[1];
    if (qv) setActive('carViewBtns', 'view', qv);
    const qr = (location.search.match(/[?&]right=(pred|err)/) || [])[1];
    if (qr) setActive('carRightBtns', 'right', qr);
    try {
      await loadMeta();
    } catch (e) {
      document.getElementById('car').style.display = 'none';
      return;
    }
    vGT = makeViewer('car-viewer-gt');
    vBase = makeViewer('car-viewer-base');
    vOurs = makeViewer('car-viewer-ours');
    link(vGT, vBase, vOurs);
    wire('carDsBtns', 'ds', switchDataset);
    wire('carViewBtns', 'view', refresh3D);
    wire('carRightBtns', 'right', async () => { renderSlices(); await refresh3D(); });
    wire('carPlaneBtns', 'plane', async () => { renderSlices(); renderBars(); });
    wire('carFieldBtns', 'field', async () => { renderSlices(); renderBars(); });
    fillMetrics();
    renderSlices();
    await refresh3D();
    frontThreeQuarter(vGT);
    vGT.rw.render();
    [vGT, vBase, vOurs].forEach((v) => v.container.classList.remove('loading'));
    if (!/[?&]noturn/.test(location.search)) turntable();
  });
})();

// "Show baseline" checkboxes (SMR viewer and car section): hide every .baseline element in that section.
window.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('.base-toggle input').forEach((cb) => {
    const sec = document.getElementById(cb.dataset.section);
    if (!sec) return;
    const apply = () => {
      sec.classList.toggle('no-base', !cb.checked);
      window.dispatchEvent(new Event('resize'));
    };
    cb.addEventListener('change', apply);
    if (new RegExp('[?&]nobase').test(location.search)) cb.checked = false;
    if (new RegExp('[?&]base(&|$)').test(location.search)) cb.checked = true;
    apply();
  });
});
