(function() {
  const webglErr = __WEBGL_ERR_JSON__;
  const bundle = JSON.parse(document.getElementById("hitsMeta").textContent || "{}");
  const hits = bundle.hits || [];
  const controls = bundle.controls || [];
  const anchors = bundle.anchors || [];
  const recFmt = bundle.rec_fmt || "pdb";
  let refFmt = bundle.ref_fmt || "sdf";

  const storageKey = "dockstudio_md_shortlist_" + (bundle.run_name || "default");
  const uiKey = "dockstudio_ui_" + (bundle.run_name || "default");
  const hintKey = "dockstudio_hint_" + (bundle.run_name || "default");

  const POLAR_ELEMS = new Set(["N", "O", "S", "F", "CL", "BR"]);

  const state = {
    selectedKey: hits.length ? hits[0].key : "",
    showDocked: true,
    showCocrystal: true,
    showBoltz: true,
    showPocket: true,
    pocketRadius: 5.0,
    recStyle: "cartoon",
    showContacts: true,
    showLabels: true,
    showDistLabels: true,
    showSurface: false,
    spinning: false,
    lightTheme: false,
    scatterY: "cnn",
    contactTypes: {
      hbond: true,
      pi_stacking: true,
      salt_hal: true,
      hydrophobic: true,
    },
    shortlist: new Set(),
    prevStyledResis: [],
    pocketCache: new Map(),
    clientContactCache: new Map(),
    activeLabels: [],
    activeShapes: [],
    recBaseAppliedKey: "",
    pendingKey: null,
    selectScheduled: false,
    firstRenderDone: false,
    userLoadedRefName: "",
  };

  function loadShortlist() {
    try { return new Set(JSON.parse(localStorage.getItem(storageKey) || "[]")); }
    catch (_) { return new Set(); }
  }
  function persistShortlist() {
    try { localStorage.setItem(storageKey, JSON.stringify(Array.from(state.shortlist))); } catch (_) {}
    const el = document.getElementById("shortlistCount");
    if (el) el.textContent = String(state.shortlist.size);
  }
  state.shortlist = loadShortlist();

  function loadUi() {
    try { return JSON.parse(localStorage.getItem(uiKey) || "{}") || {}; }
    catch (_) { return {}; }
  }
  function saveUi() {
    try {
      const g = (id) => document.getElementById(id);
      localStorage.setItem(uiKey, JSON.stringify({
        theme: state.lightTheme ? "light" : "dark",
        cat: g("catFilter").value,
        sort: g("sortSelect").value,
        pains: g("painsFilter").checked,
        bidentate: g("bidentateOnly").checked,
        rep: g("repOnly").checked,
        boltz: g("boltzOnly").checked,
        autoZoom: g("autoZoom").checked,
        recStyle: state.recStyle,
        pocketRadius: state.pocketRadius,
      }));
    } catch (_) {}
  }
  function applyUi(ui) {
    const g = (id) => document.getElementById(id);
    if (ui.theme === "light") state.lightTheme = true;
    if (ui.cat && g("catFilter")) g("catFilter").value = ui.cat;
    if (ui.sort && g("sortSelect")) g("sortSelect").value = ui.sort;
    for (const [id, k] of [["painsFilter", "pains"], ["bidentateOnly", "bidentate"], ["repOnly", "rep"], ["boltzOnly", "boltz"], ["autoZoom", "autoZoom"]]) {
      if (typeof ui[k] === "boolean" && g(id)) g(id).checked = ui[k];
    }
    if (ui.recStyle && ["cartoon", "line", "hide"].includes(ui.recStyle)) state.recStyle = ui.recStyle;
    if (ui.pocketRadius && [4, 5, 6].includes(Number(ui.pocketRadius))) state.pocketRadius = Number(ui.pocketRadius);
  }
  applyUi(loadUi());

  function isMobile() {
    return typeof window.matchMedia === "function" && window.matchMedia("(max-width: 820px)").matches;
  }
  function setMobileTab(tab) {
    document.body.dataset.mobileTab = tab;
    const bar = document.querySelector(".tabbar");
    if (bar) for (const b of bar.querySelectorAll("button[data-tab]")) b.classList.toggle("on", b.dataset.tab === tab);
  }
  function setStatus(msg) {
    const el = document.getElementById("statusText");
    if (el) el.textContent = msg;
  }
  function flashBadge(msg) {
    const el = document.getElementById("hudOverlayBadge");
    if (!el) return;
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(flashBadge._t);
    flashBadge._t = setTimeout(() => { el.hidden = true; }, 2200);
  }
  function escHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function numVal(v, fallback) {
    const n = parseFloat(v);
    return Number.isFinite(n) ? n : fallback;
  }
  function viewerBg() {
    const v = getComputedStyle(document.body).getPropertyValue("--stage-bg").trim();
    return v || (state.lightTheme ? "#f8fafc" : "#0b0f19");
  }
  function parseResiToken(resLabel) {
    const m = /([A-Za-z]+)?\s*(\d+)(?::([A-Za-z0-9_]+))?/.exec(resLabel || "");
    return m ? { resi: parseInt(m[2], 10), chain: m[3] || "", label: m[0] } : null;
  }
  function contactGroup(type) {
    if (type === "hbond") return "hbond";
    if (type === "pi_stacking") return "pi_stacking";
    if (type === "salt_bridge" || type === "halogen" || type === "pi_cation") return "salt_hal";
    return "hydrophobic";
  }
  function contactColor(type) {
    const g = contactGroup(type);
    if (g === "hbond") return "#fbbf24";
    if (g === "pi_stacking") return "#22d3ee";
    if (g === "salt_hal") return "#f472b6";
    return "#60a5fa";
  }
  function contactLabelZh(type, residue) {
    if (type === "hbond") return ((residue || "").startsWith("GLU179:") || (residue || "").startsWith("MET181:")) ? "铰链氢键" : "氢键";
    if (type === "pi_stacking") return "π-π 堆积";
    if (type === "salt_bridge") return "盐桥";
    if (type === "halogen") return "卤键";
    if (type === "pi_cation") return "π-阳离子";
    return "疏水";
  }

  // ---- Globals for 3Dmol ----
  let viewer = null;
  let recModel = null;
  let refModel = null;
  let ligModel = null;
  let boltzModel = null;
  let surfGen = 0;

  // ---- Header chips ----
  const hasAnyBoltz = hits.some(h => h.boltz && (h.boltz.binder_prob || h.boltz.ligand_iptm || h.boltz_pose_pdb));
  const hasAnyBoltzPose = hits.some(h => !!h.boltz_pose_pdb);
  if (hasAnyBoltz) document.getElementById("boltzOnlyWrap").style.display = "inline-flex";
  if (hasAnyBoltzPose) document.getElementById("wrapBoltzPose").style.display = "inline-flex";

  (function buildHeaderChips() {
    const chips = [];
    const funnel = bundle.funnel || {};
    if (funnel.raw && funnel.docked_success) chips.push(`<span class="chip">漏斗 ${escHtml(funnel.raw)} → ${escHtml(funnel.docked_success)}</span>`);
    if (bundle.cross_val_label) chips.push(`<span class="chip">交叉验证: ${escHtml(bundle.cross_val_label)}</span>`);
    if (hasAnyBoltz) chips.push(`<span class="chip">Boltz-2 + ${controls.length} 对照</span>`);
    for (const cf of (bundle.cofactors || [])) {
      const label = cf.note || cf.warning || (cf.resname ? `${cf.resname} ${cf.chain || ""}${cf.resi || ""}` : "");
      if (label) chips.push(`<span class="chip chip-warn">⚠ ${escHtml(String(label).slice(0, 40))}</span>`);
    }
    document.getElementById("headerChips").innerHTML = chips.join("");
  })();

  // ---- Filtering & Sorting ----
  function getFilteredHits() {
    const q = document.getElementById("searchBox").value.trim().toLowerCase();
    const cat = document.getElementById("catFilter").value;
    const painsOnly = document.getElementById("painsFilter").checked;
    const bidentateOnly = document.getElementById("bidentateOnly").checked;
    const repOnly = document.getElementById("repOnly").checked;
    const boltzOnly = document.getElementById("boltzOnly").checked;
    const sortBy = document.getElementById("sortSelect").value;

    const list = hits.filter(h => {
      if (cat === "hits" && h.kind === "control") return false;
      if (cat === "control" && h.kind !== "control") return false;
      if (cat === "boltz" && !(h.boltz && (h.boltz.binder_prob || h.boltz.ligand_iptm))) return false;
      if (cat === "shortlist" && !state.shortlist.has(h.ligand_id)) return false;
      if (painsOnly && !h.pains_clean) return false;
      if (bidentateOnly && !(h.plip_bidentate || (h.motifs || "").includes("hinge:2/2"))) return false;
      if (repOnly && !h.is_cluster_rep) return false;
      if (boltzOnly && !(h.boltz && (h.boltz.binder_prob || h.boltz.ligand_iptm))) return false;
      if (q) {
        const hay = `${h.name} ${h.ligand_id} ${h.inchikey || ""} ${h.smiles || ""} ${h.motifs || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    list.sort((a, b) => {
      if (sortBy === "affinity") return numVal(a.affinity, 999) - numVal(b.affinity, 999);
      if (sortBy === "cnn") return numVal(b.cnn_score, -1) - numVal(a.cnn_score, -1);
      if (sortBy === "pbind") return numVal(b.boltz && b.boltz.binder_prob, -1) - numVal(a.boltz && a.boltz.binder_prob, -1);
      if (sortBy === "logic50") return numVal(a.boltz && a.boltz.log_ic50, 999) - numVal(b.boltz && b.boltz.log_ic50, 999);
      if (sortBy === "dc") return numVal(a.boltz && a.boltz.centroid_dist, 999) - numVal(b.boltz && b.boltz.centroid_dist, 999);
      return a.index - b.index;
    });
    return list;
  }

  function renderList() {
    const filtered = getFilteredHits();
    const container = document.getElementById("ligList");
    const empty = document.getElementById("listEmpty");
    container.textContent = "";
    const frag = document.createDocumentFragment();
    for (const h of filtered) {
      const div = document.createElement("div");
      div.className = "card" + (h.key === state.selectedKey ? " active" : "");
      div.dataset.key = h.key;
      div.setAttribute("role", "option");
      const starred = state.shortlist.has(h.ligand_id);
      const isCtrl = h.kind === "control";
      const isBidentate = h.plip_bidentate || (h.motifs || "").includes("hinge:2/2");
      const dcVal = h.boltz ? parseFloat(h.boltz.centroid_dist) : NaN;
      const isOffSite = Number.isFinite(dcVal) && dcVal > 6.0;

      const badges = [];
      if (isCtrl) badges.push(`<span class="badge b-ctrl">阳性对照</span>`);
      else {
        if (isBidentate) badges.push(`<span class="badge b-hinge">双齿铰链</span>`);
        badges.push(`<span class="badge ${h.pains_clean ? "b-clean" : "b-warn"}">${h.pains_clean ? "Clean" : "Alert"}</span>`);
        if (isOffSite) badges.push(`<span class="badge b-danger">Boltz异位</span>`);
      }

      const metrics = [];
      if (!isCtrl) metrics.push(`<span class="metric metric-primary"><i>Aff</i><b>${escHtml(h.affinity || "—")}</b></span>`);
      if (h.boltz && h.boltz.binder_prob) metrics.push(`<span class="metric"><i>p_bind</i><b class="v-accent">${escHtml(h.boltz.binder_prob)}</b></span>`);
      if (Number.isFinite(dcVal)) {
        const cls = dcVal <= 2.5 ? "v-good" : (dcVal <= 6.0 ? "v-mid" : "v-bad");
        metrics.push(`<span class="metric"><i>dC</i><b class="${cls}">${dcVal.toFixed(2)}Å</b></span>`);
      }
      if (!isCtrl && h.cnn_score) metrics.push(`<span class="metric"><i>CNN</i><b>${escHtml(h.cnn_score)}</b></span>`);
      if (!isCtrl && h.ecr) metrics.push(`<span class="metric"><i>ECR</i><b>${escHtml(h.ecr)}</b></span>`);

      const rankTag = isCtrl ? "CTRL" : `#${escHtml(h.rank)}`;
      div.innerHTML = `
        <div class="card-top">
          <div class="card-name"><span class="rank-chip${isCtrl ? " ctrl" : ""}">${rankTag}</span><span class="name-text">${escHtml(h.name)}</span></div>
          <button type="button" class="star-btn ${starred ? "starred" : ""}" title="加入/移出 MD 候选">${starred ? "★" : "☆"}</button>
        </div>
        <div class="card-badges">${badges.join("")}</div>
        <div class="card-metrics">${metrics.join("")}</div>
      `;
      div.querySelector(".star-btn").onclick = (ev) => { ev.stopPropagation(); toggleShortlist(h.ligand_id); };
      div.onclick = () => selectFromUser(h.key);
      frag.appendChild(div);
    }
    container.appendChild(frag);
    if (empty) empty.hidden = filtered.length > 0;
    persistShortlist();
    updateActiveCard();
  }

  function updateActiveCard() {
    const h = hits.find(x => x.key === state.selectedKey);
    let active = null;
    for (const c of document.querySelectorAll("#ligList .card")) {
      const on = c.dataset.key === state.selectedKey;
      c.classList.toggle("active", on);
      if (on) active = c;
      const box = c.querySelector(".mol2d-card");
      if (on && h && h.svg2d && !box) {
        const d = document.createElement("div");
        d.className = "mol2d mol2d-card";
        d.innerHTML = h.svg2d;
        c.appendChild(d);
      } else if (!on && box) box.remove();
    }
    if (active && active.scrollIntoView) active.scrollIntoView({ block: "nearest", inline: "nearest" });
  }

  function toggleShortlist(ligId) {
    if (!ligId) return;
    if (state.shortlist.has(ligId)) state.shortlist.delete(ligId);
    else state.shortlist.add(ligId);
    persistShortlist();
    renderList();
    const cur = hits.find(x => x.key === state.selectedKey);
    if (cur) updateStarButton(cur);
  }
  function updateStarButton(h) {
    const btn = document.getElementById("btnDetailStar");
    const on = state.shortlist.has(h.ligand_id);
    btn.textContent = on ? "★ 已选 MD" : "☆ 加入 MD";
    btn.classList.toggle("on", on);
  }

  // ---- Spatial Queries ----
  function getResisNearPoint(model, pt, dist) {
    if (!model || !pt || pt.length < 3) return [];
    const r2 = dist * dist;
    const [cx, cy, cz] = pt;
    const atoms = model.selectedAtoms({ hetflag: false });
    const resSet = new Set();
    for (let i = 0; i < atoms.length; i++) {
      const a = atoms[i];
      const dx = a.x - cx, dy = a.y - cy, dz = a.z - cz;
      if (dx * dx + dy * dy + dz * dz <= r2) resSet.add(a.resi);
    }
    return Array.from(resSet);
  }

  function getResisNearModel(model, targetModel, dist) {
    if (!model || !targetModel) return [];
    const tAtoms = targetModel.selectedAtoms({});
    if (!tAtoms.length) return [];
    const r2 = dist * dist;
    const rAtoms = model.selectedAtoms({ hetflag: false });
    const resSet = new Set();
    for (let i = 0; i < rAtoms.length; i++) {
      const ra = rAtoms[i];
      for (let j = 0; j < tAtoms.length; j++) {
        const ta = tAtoms[j];
        const dx = ra.x - ta.x, dy = ra.y - ta.y, dz = ra.z - ta.z;
        if (dx * dx + dy * dy + dz * dz <= r2) { resSet.add(ra.resi); break; }
      }
    }
    return Array.from(resSet);
  }

  function getModelCentroid(model) {
    if (!model) return null;
    const atoms = model.selectedAtoms({});
    if (!atoms.length) return null;
    let sx = 0, sy = 0, sz = 0;
    for (let i = 0; i < atoms.length; i++) { sx += atoms[i].x; sy += atoms[i].y; sz += atoms[i].z; }
    return [sx / atoms.length, sy / atoms.length, sz / atoms.length];
  }

  // Client-side geometric fallback ensures dashed lines & residue labels ALWAYS work
  function getEffectiveContacts(h) {
    const pre = (h && h.contacts) || [];
    const withCoords = pre.filter(c => c.p_coords && c.l_coords);
    if (withCoords.length > 0) return { list: withCoords, source: "precomputed" };
    if (!recModel || !ligModel) return { list: [], source: "none" };
    const cacheKey = h.key || "";
    if (state.clientContactCache.has(cacheKey)) {
      return { list: state.clientContactCache.get(cacheKey), source: "client_geom" };
    }
    const rAtoms = recModel.selectedAtoms({ hetflag: false });
    const lAtoms = ligModel.selectedAtoms({});
    const bestPolar = new Map();
    const bestHydro = new Map();
    for (let i = 0; i < lAtoms.length; i++) {
      const la = lAtoms[i];
      const le = (la.elem || "").toUpperCase();
      if (le === "H") continue;
      const lPolar = POLAR_ELEMS.has(le);
      for (let j = 0; j < rAtoms.length; j++) {
        const ra = rAtoms[j];
        const re = (ra.elem || "").toUpperCase();
        if (re === "H") continue;
        const rPolar = POLAR_ELEMS.has(re);
        const dx = ra.x - la.x, dy = ra.y - la.y, dz = ra.z - la.z;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > 16.0 || d2 < 1.2) continue;
        const d = Math.sqrt(d2);
        const resKey = `${ra.resn || "RES"}${ra.resi}:${ra.chain || "A"}`;
        if (lPolar && rPolar && d <= 3.5) {
          const prev = bestPolar.get(resKey);
          if (!prev || d < prev.distance) {
            bestPolar.set(resKey, {
              type: "hbond", residue: resKey, distance: Number(d.toFixed(2)),
              detail: `${la.elem}-${ra.elem} (几何估算)`,
              p_coords: [ra.x, ra.y, ra.z], l_coords: [la.x, la.y, la.z],
            });
          }
        } else if (le === "C" && re === "C" && d <= 4.0) {
          const prev = bestHydro.get(resKey);
          if (!prev || d < prev.distance) {
            bestHydro.set(resKey, {
              type: "hydrophobic", residue: resKey, distance: Number(d.toFixed(2)),
              detail: "C-C 疏水接触 (几何估算)",
              p_coords: [ra.x, ra.y, ra.z], l_coords: [la.x, la.y, la.z],
            });
          }
        }
      }
    }
    const list = [
      ...Array.from(bestPolar.values()).sort((a, b) => a.distance - b.distance).slice(0, 10),
      ...Array.from(bestHydro.values()).sort((a, b) => a.distance - b.distance).slice(0, 10),
    ];
    state.clientContactCache.set(cacheKey, list);
    return { list, source: "client_geom" };
  }

  function getClosestPocketResAtoms(targetModel, limit) {
    if (!recModel || !targetModel) return [];
    const tAtoms = targetModel.selectedAtoms({});
    if (!tAtoms.length) return [];
    const rAtoms = recModel.selectedAtoms({ hetflag: false });
    const byRes = new Map();
    for (let i = 0; i < rAtoms.length; i++) {
      const ra = rAtoms[i];
      if ((ra.atom || "").toUpperCase() !== "CA") continue;
      let minD2 = 1e9;
      for (let j = 0; j < tAtoms.length; j++) {
        const ta = tAtoms[j];
        const dx = ra.x - ta.x, dy = ra.y - ta.y, dz = ra.z - ta.z;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < minD2) minD2 = d2;
      }
      if (minD2 <= 64.0) {
        const key = `${ra.chain || ""}:${ra.resi}`;
        if (!byRes.has(key)) byRes.set(key, { atom: ra, d2: minD2, label: `${ra.resn || ""}${ra.resi}:${ra.chain || "A"}` });
      }
    }
    return Array.from(byRes.values()).sort((a, b) => a.d2 - b.d2).slice(0, limit);
  }

  // ---- Receptor Base Style Helper ----
  function getRecBaseStyle() {
    if (state.recStyle === "hide") return {};
    if (state.recStyle === "line") return { line: { colorscheme: "slate", linewidth: 1.0, opacity: 0.72 } };
    return { cartoon: { color: state.lightTheme ? "#94a3b8" : "#526078", opacity: 0.92 } };
  }

  // ---- Decoupled Instant Layer Sync Functions (ZERO model reload!) ----
  function syncModelLayers(h) {
    if (!viewer) return;
    const baseStyle = getRecBaseStyle();
    const baseKey = `${state.recStyle}|${state.lightTheme ? "L" : "D"}`;

    if (recModel) {
      if (state.recBaseAppliedKey !== baseKey) {
        viewer.setStyle({ model: recModel }, baseStyle);
        state.recBaseAppliedKey = baseKey;
        state.prevStyledResis = [];
      }

      const anchorSet = new Set(anchors.map(a => a.resi));
      const wantPocket = state.showPocket && state.recStyle !== "hide";
      const eff = h ? getEffectiveContacts(h) : { list: [] };
      let nearResis = [];
      let contactOnly = [];
      const anchorResis = Array.from(anchorSet);
      let nextStyled = [];

      if (wantPocket) {
        const refTarget = ligModel || boltzModel || refModel;
        if (refTarget) {
          const cacheKey = `${h && h.key ? h.key : "none"}|${state.pocketRadius}|${boltzModel ? "b" : "l"}`;
          if (state.pocketCache.has(cacheKey)) nearResis = state.pocketCache.get(cacheKey);
          else {
            nearResis = getResisNearModel(recModel, refTarget, state.pocketRadius);
            state.pocketCache.set(cacheKey, nearResis);
          }
        }
        const hlSet = new Set();
        for (const r of ((h && h.highlights) || [])) hlSet.add(r.resi);
        for (const c of eff.list) {
          const p = parseResiToken(c.residue);
          if (p) hlSet.add(p.resi);
        }
        contactOnly = Array.from(hlSet).filter(r => !anchorSet.has(r));
        nextStyled = Array.from(new Set([...nearResis, ...contactOnly, ...anchorResis]));
      }

      const touched = Array.from(new Set([...state.prevStyledResis, ...nextStyled]));
      if (touched.length) viewer.setStyle({ model: recModel, resi: touched }, baseStyle);

      if (wantPocket) {
        if (nearResis.length) {
          viewer.addStyle({ model: recModel, resi: nearResis }, { ...baseStyle, stick: { colorscheme: state.lightTheme ? "grayCarbon" : "amino", radius: 0.12 } });
        }
        if (contactOnly.length) {
          viewer.addStyle({ model: recModel, resi: contactOnly }, { ...baseStyle, stick: { colorscheme: "whiteCarbon", radius: 0.16 } });
        }
        if (anchorResis.length) {
          viewer.addStyle({ model: recModel, resi: anchorResis }, { ...baseStyle, stick: { colorscheme: "yellowCarbon", radius: 0.22 } });
        }
      }
      state.prevStyledResis = nextStyled;
    }

    // Docked ligand
    const dChk = document.getElementById("showDocked");
    const dWrap = document.getElementById("wrapDockedPose");
    if (dChk) dChk.checked = state.showDocked;
    if (dWrap) dWrap.classList.toggle("on", state.showDocked && !!ligModel);
    if (ligModel) {
      ligModel.setStyle({}, state.showDocked ? { stick: { colorscheme: "greenCarbon", radius: 0.23 } } : {});
      if (state.showDocked && typeof ligModel.show === "function") ligModel.show();
      if (!state.showDocked && typeof ligModel.hide === "function") ligModel.hide();
    }

    // Co-crystal reference
    const cChk = document.getElementById("showCocrystal");
    const cWrap = document.getElementById("wrapCocrystal");
    const cLbl = document.getElementById("cocrystalLabel");
    if (cChk) cChk.checked = state.showCocrystal;
    if (!refModel) {
      if (cWrap) { cWrap.classList.add("disabled"); cWrap.classList.remove("on"); }
      if (cLbl) cLbl.textContent = "共晶对照 (未内置)";
    } else {
      if (cWrap) { cWrap.classList.remove("disabled"); cWrap.classList.toggle("on", state.showCocrystal); }
      if (cLbl) cLbl.textContent = state.userLoadedRefName ? `共晶 (${state.userLoadedRefName})` : "共晶对照";
      refModel.setStyle({}, state.showCocrystal ? { stick: { color: "#f472b6", radius: 0.17, opacity: 0.85 } } : {});
      if (state.showCocrystal && typeof refModel.show === "function") refModel.show();
      if (!state.showCocrystal && typeof refModel.hide === "function") refModel.hide();
    }

    // Boltz-2 orthogonal pose
    const bChk = document.getElementById("showBoltzPose");
    const bWrap = document.getElementById("wrapBoltzPose");
    const bLbl = document.getElementById("boltzPoseLabel");
    if (bChk && bWrap) {
      if (!boltzModel) {
        bChk.disabled = true; bWrap.classList.add("disabled"); bWrap.classList.remove("on");
        if (bLbl) bLbl.textContent = "Boltz-2 构象 (无)";
      } else {
        bChk.disabled = false; bChk.checked = state.showBoltz;
        bWrap.classList.remove("disabled"); bWrap.classList.toggle("on", state.showBoltz);
        const dcVal = parseFloat(h && h.boltz && h.boltz.centroid_dist);
        if (bLbl) bLbl.textContent = Number.isFinite(dcVal) && dcVal > 6.0 ? "Boltz-2 构象 (异位)" : "Boltz-2 构象";
        boltzModel.setStyle({}, state.showBoltz ? { stick: { colorscheme: "cyanCarbon", radius: 0.20 }, sphere: { colorscheme: "cyanCarbon", scale: 0.22 } } : {});
        if (state.showBoltz && typeof boltzModel.show === "function") boltzModel.show();
        if (!state.showBoltz && typeof boltzModel.hide === "function") boltzModel.hide();
      }
    }

    // Pocket toggle UI sync
    const pWrap = document.getElementById("wrapPocket");
    if (pWrap) {
      pWrap.classList.toggle("on", state.showPocket);
      const txtNode = Array.from(pWrap.childNodes).find(n => n.nodeType === 3 && n.nodeValue.trim());
      if (txtNode) txtNode.nodeValue = ` ${state.pocketRadius}Å 口袋侧链`;
    }
    for (const btn of document.querySelectorAll("#recStyleSeg button")) {
      btn.classList.toggle("on", btn.dataset.recStyle === state.recStyle);
    }
    for (const btn of document.querySelectorAll("#pocketRadiusSeg button")) {
      btn.classList.toggle("on", Number(btn.dataset.radius) === state.pocketRadius);
    }
  }

  function clearContactsAndShapes() {
    for (const shp of state.activeShapes) { try { viewer.removeShape(shp); } catch (_) {} }
    state.activeShapes = [];
    viewer.removeAllShapes();
  }

  function clearAllLabels() {
    for (const l of state.activeLabels) { try { viewer.removeLabel(l); } catch (_) {} }
    state.activeLabels = [];
    if (viewer && typeof viewer.removeAllLabels === "function") {
      try { viewer.removeAllLabels(); } catch (_) {}
    }
  }

  // Batched GLShape dashed cylinders (≤ 4 draw calls!)
  function syncContacts(h) {
    if (!viewer) return 0;
    clearContactsAndShapes();
    if (!state.showContacts || !h) return 0;
    const eff = getEffectiveContacts(h);
    const active = eff.list.filter(c => state.contactTypes[contactGroup(c.type)]);
    // Keep top 8 hydrophobic dashed lines so pockets stay crisp and legible
    const polar = active.filter(c => c.type !== "hydrophobic");
    const hydro = active.filter(c => c.type === "hydrophobic").slice(0, 8);
    const drawList = [...polar, ...hydro];
    if (!drawList.length) return 0;

    const byColor = new Map();
    for (const c of drawList) {
      const col = contactColor(c.type);
      if (!byColor.has(col)) byColor.set(col, []);
      byColor.get(col).push(c);
    }
    for (const [col, items] of byColor.entries()) {
      if (typeof viewer.addShape === "function") {
        const shp = viewer.addShape({ color: col });
        for (const c of items) {
          shp.addDashedCylinder({
            start: { x: c.p_coords[0], y: c.p_coords[1], z: c.p_coords[2] },
            end: { x: c.l_coords[0], y: c.l_coords[1], z: c.l_coords[2] },
            radius: c.type === "hydrophobic" ? 0.042 : 0.068,
            dashLength: 0.24,
            gapLength: 0.16,
          });
        }
        state.activeShapes.push(shp);
      } else {
        for (const c of items) {
          state.activeShapes.push(viewer.addCylinder({
            start: { x: c.p_coords[0], y: c.p_coords[1], z: c.p_coords[2] },
            end: { x: c.l_coords[0], y: c.l_coords[1], z: c.l_coords[2] },
            radius: c.type === "hydrophobic" ? 0.042 : 0.068,
            dashed: true, dashLength: 0.24, gapLength: 0.16, color: col,
          }));
        }
      }
    }
    return drawList.length;
  }

  // 3-tier smart residue labeling: anchors + contact residues + closest pocket fallback
  function syncLabels(h) {
    if (!viewer) return 0;
    clearAllLabels();
    if (!state.showLabels && !state.showDistLabels) return 0;
    const bg = state.lightTheme ? "rgba(255,255,255,0.88)" : "rgba(11,15,25,0.82)";
    const fgAnchor = state.lightTheme ? "#92400e" : "#fde68a";
    const fgRes = state.lightTheme ? "#0f172a" : "#e2e8f0";
    let nLabels = 0;

    if (state.showLabels && recModel) {
      const seenRes = new Set();
      // Tier 1: curated anchor residues
      for (const a of anchors) {
        const sel = a.chain ? { chain: a.chain, resi: a.resi, atom: "CA" } : { resi: a.resi, atom: "CA" };
        const atoms = recModel.selectedAtoms(sel);
        if (atoms && atoms.length) {
          seenRes.add(a.resi);
          state.activeLabels.push(viewer.addLabel(a.label, {
            position: { x: atoms[0].x, y: atoms[0].y, z: atoms[0].z },
            fontSize: 11, fontColor: fgAnchor, backgroundColor: bg, backgroundOpacity: 0.85, borderThickness: 0,
          }));
          nLabels++;
        }
      }
      // Tier 2: interacting contact residues for current hit
      const eff = h ? getEffectiveContacts(h) : { list: [] };
      const picked = eff.list.filter(c => state.contactTypes[contactGroup(c.type)]).slice(0, 10);
      for (const c of picked) {
        const tok = parseResiToken(c.residue);
        if (!tok || seenRes.has(tok.resi)) continue;
        seenRes.add(tok.resi);
        const sel = tok.chain ? { chain: tok.chain, resi: tok.resi, atom: "CA" } : { resi: tok.resi, atom: "CA" };
        let atoms = recModel.selectedAtoms(sel);
        if (!atoms || !atoms.length) atoms = recModel.selectedAtoms({ resi: tok.resi, atom: "CA" });
        const pos = (atoms && atoms.length) ? { x: atoms[0].x, y: atoms[0].y, z: atoms[0].z }
          : (c.p_coords ? { x: c.p_coords[0], y: c.p_coords[1], z: c.p_coords[2] } : null);
        if (!pos) continue;
        state.activeLabels.push(viewer.addLabel(c.residue, {
          position: pos, fontSize: 10.5, fontColor: contactColor(c.type),
          backgroundColor: bg, backgroundOpacity: 0.82, borderThickness: 0,
        }));
        nLabels++;
      }
      // Tier 3: closest pocket residues fallback when neither anchors nor contacts exist
      if (nLabels === 0) {
        const near = getClosestPocketResAtoms(ligModel || boltzModel || refModel, 6);
        for (const item of near) {
          state.activeLabels.push(viewer.addLabel(item.label, {
            position: { x: item.atom.x, y: item.atom.y, z: item.atom.z },
            fontSize: 10.5, fontColor: fgRes, backgroundColor: bg, backgroundOpacity: 0.8, borderThickness: 0,
          }));
          nLabels++;
        }
      }
    }

    // Distance mid-point labels on dashed contacts
    if (state.showContacts && state.showDistLabels && h) {
      const eff = getEffectiveContacts(h);
      const drawable = eff.list.filter(c => state.contactTypes[contactGroup(c.type)] && c.type !== "hydrophobic")
        .sort((a, b) => numVal(a.distance, 99) - numVal(b.distance, 99)).slice(0, 8);
      for (const c of drawable) {
        const col = contactColor(c.type);
        state.activeLabels.push(viewer.addLabel(`${c.distance}Å`, {
          position: {
            x: (c.p_coords[0] + c.l_coords[0]) / 2,
            y: (c.p_coords[1] + c.l_coords[1]) / 2,
            z: (c.p_coords[2] + c.l_coords[2]) / 2,
          },
          fontSize: 9.5, fontColor: col, backgroundColor: bg, backgroundOpacity: 0.78, borderThickness: 0,
        }));
      }
    }
    return nLabels;
  }

  function toggleSurface(show) {
    if (!viewer) return;
    surfGen += 1;
    const myGen = surfGen;
    viewer.removeAllSurfaces();
    if (show && recModel) {
      let pocketResis = bundle.box_center
        ? getResisNearPoint(recModel, bundle.box_center, 10.5)
        : [];
      if (!pocketResis.length) pocketResis = getResisNearModel(recModel, ligModel || boltzModel || refModel, 6.5);
      if (pocketResis.length) {
        const sel = { model: recModel, hetflag: false, resi: pocketResis };
        const res = viewer.addSurface(
          $3Dmol.SurfaceType.VDW,
          { opacity: 0.36, color: state.lightTheme ? "#94a3b8" : "#cbd5e1" },
          sel
        );
        if (res && typeof res.then === "function") {
          res.then(() => {
            if (myGen !== surfGen || !state.showSurface) viewer.removeAllSurfaces();
            viewer.render();
          });
        }
      }
    }
    viewer.render();
  }

  function zoomPocket(durationMs) {
    if (!viewer) return;
    const dur = Number.isFinite(durationMs) ? durationMs : 280;
    const focus = ligModel || boltzModel || refModel;
    if (focus) {
      viewer.zoomTo({ model: focus }, dur);
      if (typeof viewer.zoom === "function") viewer.zoom(0.72, dur);
    } else if (anchors.length && recModel) viewer.zoomTo({ model: recModel, resi: anchors.map(a => a.resi) }, dur);
    else viewer.zoomTo();
  }

  function focusContact(c) {
    if (!viewer || !c || !c.p_coords || !c.l_coords) return;
    const mid = {
      x: (c.p_coords[0] + c.l_coords[0]) / 2,
      y: (c.p_coords[1] + c.l_coords[1]) / 2,
      z: (c.p_coords[2] + c.l_coords[2]) / 2,
    };
    viewer.setView(viewer.getView());
    if (recModel) {
      const tok = parseResiToken(c.residue);
      if (tok) {
        viewer.zoomTo({ model: recModel, resi: [tok.resi] }, 260);
        flashBadge(`已定位: ${c.residue} (${c.distance} Å)`);
        return;
      }
    }
    viewer.zoomTo({ x: mid.x, y: mid.y, z: mid.z }, 260);
  }

  // ---- Detail Panel ----
  function renderDetail(h) {
    document.getElementById("detailTitle").textContent = h.name || h.ligand_id;
    const isCtrl = h.kind === "control";
    document.getElementById("detailSub").textContent = isCtrl
      ? `阳性对照 · ID ${h.ligand_id}`
      : `Rank #${h.rank} · ID ${h.ligand_id} · Cluster #${h.cluster_id || "—"} (${h.is_cluster_rep ? "簇代表" : "成员"})`;
    updateStarButton(h);

    const blocks = [];
    if (!isCtrl) {
      const b0 = h.boltz || {};
      const pb0 = parseFloat(b0.binder_prob);
      const pbCls0 = Number.isFinite(pb0) ? (pb0 >= 0.4 ? "v-good" : (pb0 >= 0.25 ? "v-mid" : "")) : "";
      blocks.push(`<div class="tiles">
        <div class="tile"><span class="tile-label">Vina 亲和力</span><span class="tile-value">${escHtml(h.affinity || "—")}<span class="tile-unit">kcal/mol</span></span><span class="tile-note">± ${escHtml(h.aff_std || "—")}</span></div>
        <div class="tile"><span class="tile-label">GNINA CNN</span><span class="tile-value">${escHtml(h.cnn_score || "—")}</span><span class="tile-note">CNNaff ${escHtml(h.cnn_affinity || "—")}</span></div>
        <div class="tile"><span class="tile-label">ECR 排名</span><span class="tile-value">#${escHtml(h.ecr_rank || h.rank || "—")}</span><span class="tile-note">ECR ${escHtml(h.ecr || "—")}</span></div>
        ${b0.binder_prob
          ? `<div class="tile"><span class="tile-label">Boltz p_bind</span><span class="tile-value ${pbCls0}">${escHtml(b0.binder_prob)}</span><span class="tile-note">logIC50 ${escHtml(b0.log_ic50 || "—")}</span></div>`
          : `<div class="tile"><span class="tile-label">构象应变</span><span class="tile-value">${escHtml(h.strain || "—")}<span class="tile-unit">kcal/mol</span></span><span class="tile-note">${escHtml(h.strain_method || "—")}</span></div>`}
      </div>`);
    }

    if (h.svg2d) {
      blocks.push(`<div class="sec"><h2>二维结构<span class="sec-meta">${h.svg2d_kind === "pose" ? "对接构象" : "SMILES"}</span></h2><div class="mol2d mol2d-detail">${h.svg2d}</div></div>`);
    }

    if (!isCtrl) {
      const pbTxt = h.posebusters_ok === "1" || h.posebusters_ok === "True" ? '<span class="v-good">PASS</span>' : escHtml(h.posebusters_ok || "—");
      const gateTxt = h.geom_gate === "PASS" ? '<span class="v-good">PASS</span>' : escHtml(h.geom_gate || "—");
      blocks.push(`<div class="sec"><h2>核心对接与打分指标</h2><div class="kv-grid">
        <div class="kv"><span>Vina Affinity</span><strong>${escHtml(h.affinity || "—")} ± ${escHtml(h.aff_std || "—")} kcal/mol</strong></div>
        <div class="kv"><span>Seed RMSD</span><strong>${escHtml(h.pose_rmsd || "—")} Å</strong></div>
        <div class="kv"><span>GNINA CNN_Score</span><strong>${escHtml(h.cnn_score || "—")}</strong></div>
        <div class="kv"><span>GNINA CNN_Affinity</span><strong>${escHtml(h.cnn_affinity || "—")}</strong></div>
        <div class="kv"><span>ECR Score / Rank</span><strong>${escHtml(h.ecr || "—")} (#${escHtml(h.ecr_rank || h.rank)})</strong></div>
        <div class="kv"><span>Anchor Match Ratio</span><strong>${escHtml(h.anchor_ratio || "—")}</strong></div>
        <div class="kv"><span>PoseBusters / 门控</span><strong>${pbTxt} / ${gateTxt}</strong></div>
        <div class="kv"><span>LE / LLE / SILE</span><strong>${escHtml(h.le || "—")} / ${escHtml(h.lle || "—")} / ${escHtml(h.sile || "—")}</strong></div>
      </div></div>`);
    }

    if (h.boltz && (h.boltz.binder_prob || h.boltz.ligand_iptm)) {
      const b = h.boltz;
      const dc = parseFloat(b.centroid_dist);
      const dcCls = Number.isFinite(dc) ? (dc <= 2.5 ? "v-good" : (dc <= 6.0 ? "v-mid" : "v-bad")) : "";
      let ctrlTbl = "";
      if (controls.length) {
        const rowsHtml = controls.map(c => {
          const cb = c.boltz || {};
          return `<tr><td>${escHtml(c.name.split("_CID")[0])}</td><td>${escHtml(cb.ligand_iptm || "—")}</td><td>${escHtml(cb.binder_prob || "—")}</td><td>${escHtml(cb.log_ic50 || "—")}</td></tr>`;
        }).join("");
        ctrlTbl = `<table class="mini-tbl"><thead><tr><th>对照分子</th><th>ipTM</th><th>p_bind</th><th>logIC50</th></tr></thead><tbody>${rowsHtml}</tbody></table>`;
      }
      blocks.push(`<div class="sec"><h2>Boltz-2 正交共折叠与亲和力</h2><div class="kv-grid">
        <div class="kv"><span>结合概率 p_bind</span><strong class="v-accent">${escHtml(b.binder_prob || "—")}</strong></div>
        <div class="kv"><span>预测 logIC50</span><strong>${escHtml(b.log_ic50 || "—")}</strong></div>
        <div class="kv"><span>Ligand ipTM</span><strong>${escHtml(b.ligand_iptm || "—")}</strong></div>
        <div class="kv"><span>与对接质心距离 dC</span><strong class="${dcCls}">${escHtml(b.centroid_dist || "—")} Å</strong></div>
      </div>${ctrlTbl}</div>`);
    }

    if (h.cross_val && h.cross_val.secondary_affinity) {
      const cv = h.cross_val;
      blocks.push(`<div class="sec"><h2>跨构象交叉验证 (${escHtml(cv.secondary_label || "Secondary")})</h2><div class="kv-grid">
        <div class="kv"><span>次构象 Affinity</span><strong>${escHtml(cv.secondary_affinity)} kcal/mol</strong></div>
        <div class="kv"><span>ΔAff Spread</span><strong>${escHtml(cv.affinity_spread || "—")} kcal/mol</strong></div>
      </div></div>`);
    }

    if (!isCtrl) {
      const eff = getEffectiveContacts(h);
      const srcTag = eff.source === "client_geom" ? "客户端几何估算" : (eff.list.length ? "PLIP / 内置几何" : "无坐标明细");
      const itemsHtml = eff.list.map((c, i) => {
        const g = contactGroup(c.type);
        const cls = c.type === "hbond"
          ? (((c.residue || "").startsWith("GLU179:") || (c.residue || "").startsWith("MET181:")) ? "c-hinge" : "c-hbond")
          : (g === "pi_stacking" ? "c-pi" : (g === "salt_hal" ? "c-salt" : "c-hydro"));
        const ang = c.angle != null ? `, ${c.angle}°` : "";
        return `<button type="button" class="contact-item ${cls}" data-cidx="${i}" title="点击定位到 3D 残基"><span><b>${escHtml(contactLabelZh(c.type, c.residue))}</b> · ${escHtml(c.residue)} ${escHtml(c.detail || "")}</span><span>${escHtml(c.distance)} Å${ang}</span></button>`;
      }).join("") || `<div class="sub">暂无相互作用数据（点击“作用虚线”可切换客户端估算）</div>`;

      blocks.push(`<div class="sec">
        <h2>关键锚点与相互作用 (${eff.list.length})<span class="sec-meta">${srcTag}</span></h2>
        <div class="pill-row">
          <span class="badge ${h.plip_bidentate ? "b-hinge" : "b-cat"}">${h.plip_bidentate ? "✓ 双齿铰链" : "常规结合"}</span>
          <span class="badge b-cat">HBond ${escHtml(h.plip_hbonds || h.plip_hbond || "0")}</span>
          <span class="badge b-cat">疏水 ${escHtml(h.plip_hydrophobic || "0")}</span>
        </div>
        ${h.motifs ? `<div class="sub" style="margin-bottom:6px;">${escHtml(h.motifs)}</div>` : ""}
        ${itemsHtml}
      </div>`);
    }

    const alertCls = h.pains_clean ? "v-good" : "v-mid";
    blocks.push(`<div class="sec"><h2>化学标识与结构警报</h2>
      <div class="${alertCls}" style="font-size:11.5px;margin-bottom:4px;">${escHtml(h.alerts || "Clean (无结构警报)")}</div>
      ${h.inchikey ? `<div class="sub">InChIKey: <code>${escHtml(h.inchikey)}</code></div>` : ""}
      <div class="smiles-box">${escHtml(h.smiles || "—")}</div>
      <div style="margin-top:8px;"><button type="button" class="btn btn-sm" id="btnCopySmiles">复制 SMILES</button></div>
    </div>`);

    const bodyEl = document.getElementById("detailBody");
    bodyEl.innerHTML = blocks.join("");

    const effNow = isCtrl ? { list: [] } : getEffectiveContacts(h);
    for (const btn of bodyEl.querySelectorAll(".contact-item[data-cidx]")) {
      btn.onclick = () => focusContact(effNow.list[Number(btn.dataset.cidx)]);
    }
    const copyBtn = document.getElementById("btnCopySmiles");
    if (copyBtn && navigator.clipboard) {
      copyBtn.onclick = () => {
        navigator.clipboard.writeText(h.smiles || "").then(() => {
          copyBtn.textContent = "已复制 ✓";
          setTimeout(() => { copyBtn.textContent = "复制 SMILES"; }, 1200);
        }).catch(() => {});
      };
    }
  }

  // ---- Draw Hit in 3D ----
  function drawMolecule3D(h) {
    if (!viewer) return;
    if (ligModel) { viewer.removeModel(ligModel); ligModel = null; }
    if (boltzModel) { viewer.removeModel(boltzModel); boltzModel = null; }
    clearContactsAndShapes();
    clearAllLabels();

    if (h.pose_text) ligModel = viewer.addModel(h.pose_text, h.pose_fmt || "sdf");
    if (h.boltz_pose_pdb) boltzModel = viewer.addModel(h.boltz_pose_pdb, "pdb");

    syncModelLayers(h);
    const nLines = syncContacts(h);
    const nLbl = syncLabels(h);
    if (state.showSurface && !bundle.box_center) toggleSurface(true);

    const autoZoom = document.getElementById("autoZoom");
    if ((ligModel || boltzModel) && autoZoom && autoZoom.checked) {
      viewer.zoomTo({ model: ligModel || boltzModel }, 0);
    }
    viewer.render();

    if (!state.firstRenderDone) {
      state.firstRenderDone = true;
      const ld = document.getElementById("viewerLoading");
      if (ld) ld.hidden = true;
    }
    return { nLines, nLbl };
  }

  function refreshOverlaysOnly() {
    if (!viewer) return;
    const h = hits.find(x => x.key === state.selectedKey);
    if (!h) return;
    syncModelLayers(h);
    const nLines = syncContacts(h);
    const nLbl = syncLabels(h);
    viewer.render();
    return { nLines, nLbl };
  }

  function applySelect(key) {
    const h = hits.find(x => x.key === key) || hits[0];
    if (!h) return;
    state.selectedKey = h.key;
    updateActiveCard();
    const res = drawMolecule3D(h) || { nLines: 0, nLbl: 0 };
    renderDetail(h);
    try { history.replaceState(null, "", "#hit=" + encodeURIComponent(h.key)); } catch (_) {}
    let extra = "";
    if (ligModel && refModel && state.showCocrystal) {
      const a = getModelCentroid(ligModel), b = getModelCentroid(refModel);
      if (a && b) extra = ` | 共晶质心距 ${Math.hypot(a[0]-b[0], a[1]-b[1], a[2]-b[2]).toFixed(2)}Å`;
    }
    setStatus(`${h.ligand_id} | Aff=${h.affinity || "—"}${extra} | 虚线 ${res.nLines} · 标签 ${res.nLbl}`);
  }

  function requestSelect(key) {
    state.pendingKey = key;
    if (state.selectScheduled) return;
    state.selectScheduled = true;
    let done = false;
    const flush = () => {
      if (done) return;
      done = true; state.selectScheduled = false;
      const k = state.pendingKey; state.pendingKey = null;
      if (k != null) applySelect(k);
    };
    if (typeof requestAnimationFrame === "function") requestAnimationFrame(flush);
    setTimeout(flush, 60);
  }
  function selectFromUser(key) {
    requestSelect(key);
    if (isMobile()) setMobileTab("viewer");
  }

  // ---- Offline Co-Crystal File Loader (Button + Drag & Drop) ----
  function loadExternalCocrystal(file) {
    if (!file || !viewer) return;
    const reader = new FileReader();
    reader.onload = () => {
      const text = String(reader.result || "");
      if (!text.trim()) return;
      const ext = (file.name.split(".").pop() || "sdf").toLowerCase();
      const fmt = ["sdf", "mol", "pdb", "mol2", "pdbqt"].includes(ext) ? (ext === "mol" ? "sdf" : ext) : "sdf";
      if (refModel) { try { viewer.removeModel(refModel); } catch (_) {} refModel = null; }
      try {
        refModel = viewer.addModel(text, fmt);
        refFmt = fmt;
        state.userLoadedRefName = file.name.slice(0, 18);
        state.showCocrystal = true;
        refreshOverlaysOnly();
        const nAtoms = refModel.selectedAtoms({}).length;
        setStatus(`已加载参考共晶 ${file.name} (${nAtoms} 原子)`);
        flashBadge(`共晶已加载: ${file.name}`);
      } catch (err) {
        setStatus("加载共晶失败: " + err);
      }
    };
    reader.readAsText(file);
  }

  // ---- Pure-SVG Interactive Scatter Plot ----
  function renderScatter() {
    const wrap = document.getElementById("scatterWrap");
    if (!wrap) return;
    const yKey = state.scatterY;
    const pts = [];
    for (const h of hits) {
      if (h.kind === "control") continue;
      const x = parseFloat(h.affinity);
      const y = yKey === "cnn" ? parseFloat(h.cnn_score) : (yKey === "ecr" ? parseFloat(h.ecr) : parseFloat(h.sile));
      if (Number.isFinite(x) && Number.isFinite(y)) pts.push({ h, x, y });
    }
    if (!pts.length) {
      wrap.innerHTML = `<div class="empty"><div class="empty-title">暂无足够指标绘制散点图</div></div>`;
      return;
    }
    const W = 700, H = 360, P = 50;
    const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
    let minX = Math.min(...xs), maxX = Math.max(...xs);
    let minY = Math.min(...ys), maxY = Math.max(...ys);
    if (maxX - minX < 0.2) { minX -= 0.5; maxX += 0.5; }
    if (maxY - minY < 0.1) { minY -= 0.2; maxY += 0.2; }
    const sx = (v) => P + ((v - minX) / (maxX - minX)) * (W - 2 * P);
    const sy = (v) => H - P - ((v - minY) / (maxY - minY)) * (H - 2 * P);
    const yTitle = yKey === "cnn" ? "GNINA CNN_Score" : (yKey === "ecr" ? "ECR_Score" : "SILE");
    const circles = pts.map(p => {
      const sel = p.h.key === state.selectedKey;
      const star = state.shortlist.has(p.h.ligand_id);
      const fill = p.h.pains_clean ? "#34d399" : "#fbbf24";
      const stroke = star ? "#fbbf24" : (sel ? "#38bdf8" : "rgba(255,255,255,0.4)");
      const sw = (star || sel) ? 2.5 : 1;
      return `<circle class="scatter-dot" data-key="${escHtml(p.h.key)}" cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${sel ? 7 : 5.5}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"><title>${escHtml(p.h.name)} | Aff=${p.x} | ${yTitle}=${p.y}</title></circle>`;
    }).join("");
    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">
      <line x1="${P}" y1="${H-P}" x2="${W-P}" y2="${H-P}" stroke="currentColor" stroke-opacity="0.25"/>
      <line x1="${P}" y1="${P}" x2="${P}" y2="${H-P}" stroke="currentColor" stroke-opacity="0.25"/>
      <text x="${W/2}" y="${H-12}" text-anchor="middle" fill="currentColor" fill-opacity="0.7" font-size="11">Vina Affinity (kcal/mol) ← 越左越强</text>
      <text x="16" y="${H/2}" text-anchor="middle" transform="rotate(-90 16 ${H/2})" fill="currentColor" fill-opacity="0.7" font-size="11">${yTitle} ↑</text>
      <text x="${P}" y="${H-P+16}" fill="currentColor" fill-opacity="0.55" font-size="10">${minX.toFixed(2)}</text>
      <text x="${W-P}" y="${H-P+16}" text-anchor="end" fill="currentColor" fill-opacity="0.55" font-size="10">${maxX.toFixed(2)}</text>
      <text x="${P-6}" y="${H-P}" text-anchor="end" fill="currentColor" fill-opacity="0.55" font-size="10">${minY.toFixed(2)}</text>
      <text x="${P-6}" y="${P+4}" text-anchor="end" fill="currentColor" fill-opacity="0.55" font-size="10">${maxY.toFixed(2)}</text>
      ${circles}
    </svg>`;
    for (const c of wrap.querySelectorAll(".scatter-dot")) {
      c.onclick = () => {
        document.getElementById("scatterModal").hidden = true;
        selectFromUser(c.dataset.key);
      };
    }
  }

  function exportShortlistCsv() {
    const selected = hits.filter(h => state.shortlist.has(h.ligand_id));
    if (!selected.length) { flashBadge("MD 候选篮为空"); return; }
    const cols = ["Rank", "Ligand_ID", "Ligand_Name", "Affinity", "CNN_Score", "ECR_Score", "Boltz_p_bind", "Boltz_logIC50", "Boltz_dC_A", "SMILES"];
    const lines = [cols.join(",")];
    for (const h of selected) {
      const b = h.boltz || {};
      lines.push([h.rank, h.ligand_id, h.name, h.affinity, h.cnn_score, h.ecr, b.binder_prob || "", b.log_ic50 || "", b.centroid_dist || "", h.smiles]
        .map(v => '"' + String(v == null ? "" : v).replace(/"/g, '""') + '"').join(","));
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob(["\ufeff" + lines.join("\n")], { type: "text/csv;charset=utf-8;" }));
    a.download = "md_shortlist.csv";
    a.click();
  }

  function syncThemeUi() {
    document.body.classList.toggle("light-theme", state.lightTheme);
    const lbl = document.getElementById("themeLabel");
    if (lbl) lbl.textContent = state.lightTheme ? "深色" : "浅色";
    if (viewer) viewer.setBackgroundColor(viewerBg());
  }

  // ---- Wire List/Modal Events ----
  document.getElementById("searchBox").addEventListener("input", renderList);
  for (const id of ["catFilter", "sortSelect", "painsFilter", "bidentateOnly", "repOnly", "boltzOnly"]) {
    document.getElementById(id).addEventListener("change", () => { saveUi(); renderList(); });
  }
  document.getElementById("autoZoom").addEventListener("change", saveUi);
  document.getElementById("btnResetFilters").onclick = () => {
    document.getElementById("searchBox").value = "";
    document.getElementById("catFilter").value = "all";
    document.getElementById("sortSelect").value = "default";
    for (const id of ["painsFilter", "bidentateOnly", "repOnly", "boltzOnly"]) document.getElementById(id).checked = false;
    saveUi(); renderList();
  };
  document.getElementById("btnDetailStar").onclick = () => {
    const h = hits.find(x => x.key === state.selectedKey);
    if (h) toggleShortlist(h.ligand_id);
  };
  document.getElementById("btnExportCsv").onclick = exportShortlistCsv;
  document.getElementById("btnCopyIds").onclick = () => {
    const ids = Array.from(state.shortlist).join(", ");
    if (ids && navigator.clipboard) navigator.clipboard.writeText(ids).then(() => flashBadge("已复制 ID")).catch(() => {});
  };
  document.getElementById("btnClearShortlist").onclick = () => {
    state.shortlist.clear(); persistShortlist(); renderList();
    const h = hits.find(x => x.key === state.selectedKey);
    if (h) updateStarButton(h);
  };

  document.getElementById("btnHelp").onclick = () => { document.getElementById("helpModal").hidden = false; };
  document.getElementById("btnHelpClose").onclick = () => { document.getElementById("helpModal").hidden = true; };
  document.getElementById("helpModal").addEventListener("click", (e) => { if (e.target.id === "helpModal") e.target.hidden = true; });
  document.getElementById("btnScatter").onclick = () => { renderScatter(); document.getElementById("scatterModal").hidden = false; };
  document.getElementById("btnScatterClose").onclick = () => { document.getElementById("scatterModal").hidden = true; };
  document.getElementById("scatterModal").addEventListener("click", (e) => { if (e.target.id === "scatterModal") e.target.hidden = true; });
  for (const b of document.querySelectorAll("#scatterYSeg button")) {
    b.onclick = () => {
      state.scatterY = b.dataset.y;
      for (const x of document.querySelectorAll("#scatterYSeg button")) x.classList.toggle("on", x === b);
      renderScatter();
    };
  }

  const tabbar = document.querySelector(".tabbar");
  if (tabbar) tabbar.addEventListener("click", (ev) => {
    const b = ev.target.closest("button[data-tab]");
    if (b) setMobileTab(b.dataset.tab);
  });

  // Restore hash
  {
    const m = /[#&]hit=([^&]+)/.exec(location.hash || "");
    if (m) {
      try { const k = decodeURIComponent(m[1]); if (hits.some(x => x.key === k)) state.selectedKey = k; } catch (_) {}
    }
  }
  syncThemeUi();
  renderList();

  // ---- WebGL Init ----
  const probeCanvas = document.createElement("canvas");
  const gl = probeCanvas.getContext("webgl2") || probeCanvas.getContext("webgl") || probeCanvas.getContext("experimental-webgl");
  if (!gl || typeof $3Dmol === "undefined") {
    const box = document.getElementById("webglAlert");
    box.style.display = "block";
    box.textContent = webglErr;
    const ld = document.getElementById("viewerLoading");
    if (ld) ld.hidden = true;
    if (hits.length) renderDetail(hits[0]);
    return;
  }

  if (typeof $3Dmol.setSyncSurface === "function") $3Dmol.setSyncSurface(true);
  viewer = $3Dmol.createViewer("viewport", { backgroundColor: viewerBg() });

  const recRaw = document.getElementById("recData").textContent || "";
  if (recRaw.trim()) recModel = viewer.addModel(recRaw, recFmt);
  const refRaw = document.getElementById("cocrystalData").textContent || "";
  if (refRaw.trim()) refModel = viewer.addModel(refRaw, refFmt);

  // ---- 3D HUD Instant Toggle Bindings (NO model teardown!) ----
  document.getElementById("showDocked").onchange = (e) => {
    state.showDocked = e.currentTarget.checked;
    refreshOverlaysOnly();
    setStatus(state.showDocked ? "已显示对接构象" : "已隐藏对接构象");
  };
  document.getElementById("showCocrystal").onchange = (e) => {
    if (!refModel) {
      e.currentTarget.checked = false;
      state.showCocrystal = false;
      flashBadge("当前包未内置共晶，请点击“加载共晶”或直接拖入 SDF/PDB");
      document.getElementById("cocrystalFileInput").click();
      return;
    }
    state.showCocrystal = e.currentTarget.checked;
    refreshOverlaysOnly();
    const nAtoms = refModel.selectedAtoms({}).length;
    setStatus(state.showCocrystal ? `已显示共晶对照 (${nAtoms} 原子)` : "已隐藏共晶对照");
  };
  document.getElementById("btnLoadCocrystal").onclick = () => document.getElementById("cocrystalFileInput").click();
  document.getElementById("cocrystalFileInput").onchange = (e) => {
    const f = e.currentTarget.files && e.currentTarget.files[0];
    if (f) loadExternalCocrystal(f);
    e.currentTarget.value = "";
  };
  document.getElementById("showBoltzPose").onchange = (e) => {
    state.showBoltz = e.currentTarget.checked;
    refreshOverlaysOnly();
    if (boltzModel) {
      const nAtoms = boltzModel.selectedAtoms({}).length;
      setStatus(state.showBoltz ? `已显示 Boltz-2 构象 (${nAtoms} 原子)` : "已隐藏 Boltz-2 构象");
    }
  };
  document.getElementById("showPocket").onchange = (e) => {
    state.showPocket = e.currentTarget.checked;
    refreshOverlaysOnly();
    setStatus(state.showPocket ? `已显示 ${state.pocketRadius}Å 口袋侧链` : "已隐藏口袋侧链");
  };
  document.getElementById("btnContacts").onclick = (e) => {
    state.showContacts = !state.showContacts;
    e.currentTarget.classList.toggle("on", state.showContacts);
    const res = refreshOverlaysOnly() || { nLines: 0 };
    setStatus(state.showContacts ? `已显示作用虚线 (${res.nLines} 条)` : "已隐藏作用虚线");
  };
  document.getElementById("btnLabels").onclick = (e) => {
    state.showLabels = !state.showLabels;
    e.currentTarget.classList.toggle("on", state.showLabels);
    const res = refreshOverlaysOnly() || { nLbl: 0 };
    setStatus(state.showLabels ? `已显示残基标签 (${res.nLbl} 个)` : "已隐藏残基标签");
  };
  document.getElementById("btnDistLabels").onclick = (e) => {
    state.showDistLabels = !state.showDistLabels;
    e.currentTarget.classList.toggle("on", state.showDistLabels);
    refreshOverlaysOnly();
    setStatus(state.showDistLabels ? "已显示虚线距离数值" : "已隐藏虚线距离数值");
  };
  for (const pill of document.querySelectorAll(".type-pill[data-ctype]")) {
    pill.onclick = () => {
      const t = pill.dataset.ctype;
      state.contactTypes[t] = !state.contactTypes[t];
      pill.classList.toggle("on", state.contactTypes[t]);
      const res = refreshOverlaysOnly() || { nLines: 0 };
      setStatus(`相互作用过滤更新：当前显示 ${res.nLines} 条虚线`);
    };
  }
  for (const btn of document.querySelectorAll("#recStyleSeg button")) {
    btn.onclick = () => {
      state.recStyle = btn.dataset.recStyle;
      saveUi();
      refreshOverlaysOnly();
      setStatus(`受体样式: ${btn.textContent}`);
    };
  }
  for (const btn of document.querySelectorAll("#pocketRadiusSeg button")) {
    btn.onclick = () => {
      state.pocketRadius = Number(btn.dataset.radius);
      saveUi();
      refreshOverlaysOnly();
      setStatus(`口袋侧链半径: ${state.pocketRadius}Å`);
    };
  }
  document.getElementById("btnSurface").onclick = (e) => {
    state.showSurface = !state.showSurface;
    e.currentTarget.classList.toggle("on", state.showSurface);
    toggleSurface(state.showSurface);
    setStatus(state.showSurface ? "已开启口袋 VDW 表面" : "已关闭口袋表面");
  };
  document.getElementById("btnSpin").onclick = (e) => {
    state.spinning = !state.spinning;
    e.currentTarget.classList.toggle("on", state.spinning);
    if (typeof viewer.spin === "function") viewer.spin(state.spinning ? "y" : false);
  };
  document.getElementById("btnFullscreen").onclick = (e) => {
    const app = document.getElementById("appRoot");
    const on = app.classList.toggle("fullscreen");
    e.currentTarget.classList.toggle("on", on);
    setTimeout(() => { viewer.resize(); viewer.render(); }, 40);
  };
  document.getElementById("btnTheme").onclick = () => {
    state.lightTheme = !state.lightTheme;
    syncThemeUi();
    saveUi();
    refreshOverlaysOnly();
    if (state.showSurface) toggleSurface(true);
  };
  document.getElementById("btnSnapshot").onclick = () => {
    try {
      const a = document.createElement("a");
      a.href = viewer.pngURI();
      a.download = (state.selectedKey || "pose") + ".png";
      a.click();
      flashBadge("PNG 已导出");
    } catch (_) {}
  };
  document.getElementById("btnZoom").onclick = () => zoomPocket(260);

  // Drag & drop reference ligand onto 3D viewport
  const vWrap = document.getElementById("viewerWrap");
  const dropOv = document.getElementById("dropOverlay");
  vWrap.addEventListener("dragover", (e) => { e.preventDefault(); dropOv.hidden = false; });
  vWrap.addEventListener("dragleave", (e) => { if (e.target === dropOv || e.target === vWrap) dropOv.hidden = true; });
  vWrap.addEventListener("drop", (e) => {
    e.preventDefault(); dropOv.hidden = true;
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) loadExternalCocrystal(f);
  });

  // Keyboard shortcuts
  document.addEventListener("keydown", (ev) => {
    const tag = ((ev.target && ev.target.tagName) || "").toLowerCase();
    const typing = tag === "input" || tag === "select" || tag === "textarea";
    if (ev.key === "Escape") {
      document.getElementById("helpModal").hidden = true;
      document.getElementById("scatterModal").hidden = true;
      const sb = document.getElementById("searchBox");
      if (sb && sb.value) { sb.value = ""; renderList(); }
      return;
    }
    if (typing) return;
    if (ev.key === "?" || (ev.key === "/" && ev.shiftKey)) { ev.preventDefault(); document.getElementById("helpModal").hidden = false; return; }
    if (ev.key === "/") { ev.preventDefault(); document.getElementById("searchBox").focus(); return; }
    if (ev.key === "r" || ev.key === "R") { document.getElementById("btnSpin").click(); return; }
    if (ev.key === "s" || ev.key === "S") { document.getElementById("btnScatter").click(); return; }
    if (ev.key === "f" || ev.key === "F") { document.getElementById("btnFullscreen").click(); return; }
    const filtered = getFilteredHits();
    if (!filtered.length) return;
    const idx = filtered.findIndex(x => x.key === state.selectedKey);
    if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
      ev.preventDefault();
      const next = ev.key === "ArrowDown" ? Math.min(filtered.length - 1, Math.max(0, idx) + 1) : Math.max(0, (idx < 0 ? 0 : idx) - 1);
      selectFromUser(filtered[next].key);
    } else if (ev.key === "Home" || ev.key === "End") {
      ev.preventDefault();
      selectFromUser(filtered[ev.key === "Home" ? 0 : filtered.length - 1].key);
    } else if (ev.key === " ") {
      ev.preventDefault();
      const h = hits.find(x => x.key === state.selectedKey);
      if (h) toggleShortlist(h.ligand_id);
    }
  });

  // Hint auto-dismiss
  {
    const hint = document.getElementById("viewerHint");
    if (hint) {
      let dismissed = false;
      try { dismissed = localStorage.getItem(hintKey) === "1"; } catch (_) {}
      if (dismissed) hint.hidden = true;
      const hide = (persist) => {
        hint.hidden = true;
        if (persist) { try { localStorage.setItem(hintKey, "1"); } catch (_) {} }
      };
      const vp = document.getElementById("viewport");
      if (vp) {
        vp.addEventListener("pointerdown", () => hide(true), { once: true });
        vp.addEventListener("wheel", () => hide(true), { once: true, passive: true });
      }
      setTimeout(() => hide(false), 8000);
    }
  }

  // Resize observer
  const vpEl = document.getElementById("viewport");
  if (typeof ResizeObserver === "function" && vpEl) {
    let rzTimer = null;
    new ResizeObserver(() => {
      clearTimeout(rzTimer);
      rzTimer = setTimeout(() => { if (viewer) { viewer.resize(); viewer.render(); } }, 50);
    }).observe(vpEl);
  }
  window.addEventListener("resize", () => { if (viewer) viewer.resize(); });

  // Expose lightweight debug handle for automated headless verification
  window.__dockstudioDebug = {
    getViewer: () => viewer,
    getState: () => ({ ...state }),
    getCounts: () => ({
      hasRec: !!recModel,
      hasRef: !!refModel,
      hasLig: !!ligModel,
      nShapes: state.activeShapes.length,
      nLabels: state.activeLabels.length,
    }),
  };

  if (hits.length > 0) {
    applySelect(state.selectedKey || hits[0].key);
    zoomPocket(0);
  } else {
    document.getElementById("viewerLoading").hidden = true;
  }
})();
