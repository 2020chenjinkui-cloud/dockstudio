(function() {
  const webglErr = __WEBGL_ERR_JSON__;
  const bundle = JSON.parse(document.getElementById("hitsMeta").textContent || "{}");
  const hits = bundle.hits || [];
  const controls = bundle.controls || [];
  const anchors = bundle.anchors || [];
  const recFmt = bundle.rec_fmt || "pdb";
  const refFmt = bundle.ref_fmt || "sdf";
  const storageKey = "dockstudio_md_shortlist_" + (bundle.run_name || "default");

  function loadShortlist() {
    try {
      return new Set(JSON.parse(localStorage.getItem(storageKey) || "[]"));
    } catch (_) {
      return new Set();
    }
  }
  function updateShortlistCount() {
    const el = document.getElementById("shortlistCount");
    if (el) el.textContent = String(state.shortlist.size);
  }
  function persistShortlist() {
    try {
      localStorage.setItem(storageKey, JSON.stringify(Array.from(state.shortlist)));
    } catch (_) {}
    updateShortlistCount();
  }

  // ---- UI preferences, deep link, mobile tabs, help, 3D hint ----
  const uiKey = "dockstudio_ui_" + (bundle.run_name || "default");
  const hintKey = "dockstudio_hint_" + (bundle.run_name || "default");

  function loadUi() {
    try { return JSON.parse(localStorage.getItem(uiKey) || "{}") || {}; } catch (_) { return {}; }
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
      }));
    } catch (_) {}
  }
  function applyUi(ui) {
    const g = (id) => document.getElementById(id);
    if (ui.theme === "light") {
      state.lightTheme = true;
      document.body.classList.add("light-theme");
    }
    if (ui.cat) g("catFilter").value = ui.cat;
    if (ui.sort) g("sortSelect").value = ui.sort;
    for (const [id, key] of [["painsFilter", "pains"], ["bidentateOnly", "bidentate"], ["repOnly", "rep"], ["boltzOnly", "boltz"], ["autoZoom", "autoZoom"]]) {
      if (typeof ui[key] === "boolean") g(id).checked = ui[key];
    }
  }
  function isMobile() {
    return typeof window.matchMedia === "function" && window.matchMedia("(max-width: 820px)").matches;
  }
  function setMobileTab(tab) {
    document.body.dataset.mobileTab = tab;
    const bar = document.querySelector(".tabbar");
    if (bar) for (const b of bar.querySelectorAll("button[data-tab]")) b.classList.toggle("on", b.dataset.tab === tab);
  }
  function viewerBg() {
    const v = getComputedStyle(document.body).getPropertyValue("--bg").trim();
    return v || (state.lightTheme ? "#ffffff" : "#0f1420");
  }
  function openHelp() { const m = document.getElementById("helpModal"); if (m) m.hidden = false; }
  function closeHelp() { const m = document.getElementById("helpModal"); if (m) m.hidden = true; }
  function helpOpen() { const m = document.getElementById("helpModal"); return !!(m && !m.hidden); }
  function syncThemeUi() {
    document.body.classList.toggle("light-theme", state.lightTheme);
    const b = document.getElementById("btnTheme");
    if (b) {
      b.classList.toggle("on", state.lightTheme);
      const lbl = document.getElementById("themeLabel");
      if (lbl) lbl.textContent = state.lightTheme ? "深色背景" : "浅色背景";
      else b.textContent = state.lightTheme ? "深色背景" : "浅色背景";
    }
    if (viewer) viewer.setBackgroundColor(viewerBg());
  }
  function syncHash(key) {
    try { history.replaceState(null, "", "#hit=" + encodeURIComponent(key)); } catch (_) {}
  }
  function keyFromHash() {
    const m = /[#&]hit=([^&]+)/.exec(location.hash || "");
    if (!m) return "";
    try { return decodeURIComponent(m[1]); } catch (_) { return ""; }
  }

  const state = {
    selectedKey: hits.length ? hits[0].key : "",
    showContacts: true,
    showLabels: true,
    showSurface: false,
    lightTheme: false,
    shortlist: loadShortlist(),
    // --- incremental 3D state (P3 perf): never restyle the whole receptor again ---
    prevStyledResis: [],
    anchorLabels: [],
    contactLabels: [],
    pocketCache: new Map(),
    pendingKey: null,
    selectScheduled: false,
    firstRenderDone: false,
  };

  const hasAnyBoltz = hits.some(h => h.boltz && (h.boltz.binder_prob || h.boltz.ligand_iptm || h.boltz_pose_pdb));
  const hasAnyBoltzPose = hits.some(h => !!h.boltz_pose_pdb);
  if (hasAnyBoltz) document.getElementById("boltzOnlyWrap").style.display = "inline-flex";
  if (hasAnyBoltzPose) document.getElementById("wrapBoltzPose").style.display = "inline-flex";

  // Header metadata chips
  const chips = [];
  const funnel = bundle.funnel || {};
  if (funnel.raw && funnel.docked_success) {
    chips.push(`<span class="chip">Funnel: ${funnel.raw} → ${funnel.docked_success}</span>`);
  }
  if (bundle.cross_val_label) {
    chips.push(`<span class="chip">交叉验证: ${bundle.cross_val_label}</span>`);
  }
  if (hasAnyBoltz) {
    chips.push(`<span class="chip">Boltz-2 + ${controls.length} 对照</span>`);
  }
  for (const cf of (bundle.cofactors || [])) {
    const label = cf.note || cf.warning || (cf.resname ? `${cf.resname} ${cf.chain || ""}${cf.resi || ""}` : "");
    if (label) chips.push(`<span class="chip chip-warn">⚠ ${String(label).slice(0, 42)}</span>`);
  }
  document.getElementById("headerChips").innerHTML = chips.join("");

  let viewer = null, recModel = null, refModel = null, ligModel = null, boltzModel = null, surfGen = 0;

  function escHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function numVal(v, fallback) {
    const n = parseFloat(v);
    return Number.isFinite(n) ? n : fallback;
  }

  function parseResiToken(resLabel) {
    const m = /([A-Za-z]+)?\s*(\d+)(?::([A-Za-z0-9_]+))?/.exec(resLabel || "");
    return m ? { resi: parseInt(m[2], 10), chain: m[3] || "A" } : null;
  }

  function contactColor(type) {
    if (type === "hbond") return "#fbbf24";
    if (type === "pi_stacking") return "#22d3ee";
    if (type === "salt_bridge" || type === "halogen" || type === "pi_cation") return "#f472b6";
    return "#60a5fa";
  }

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

    const sorted = list.slice();
    sorted.sort((a, b) => {
      if (sortBy === "affinity") return numVal(a.affinity, 999) - numVal(b.affinity, 999);
      if (sortBy === "cnn") return numVal(b.cnn_score, -1) - numVal(a.cnn_score, -1);
      if (sortBy === "pbind") return numVal(b.boltz && b.boltz.binder_prob, -1) - numVal(a.boltz && a.boltz.binder_prob, -1);
      if (sortBy === "logic50") return numVal(a.boltz && a.boltz.log_ic50, 999) - numVal(b.boltz && b.boltz.log_ic50, 999);
      if (sortBy === "dc") return numVal(a.boltz && a.boltz.centroid_dist, 999) - numVal(b.boltz && b.boltz.centroid_dist, 999);
      return a.index - b.index;
    });
    return sorted;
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
      div.setAttribute("tabindex", "-1");
      const starred = state.shortlist.has(h.ligand_id);
      const isCtrl = h.kind === "control";
      const isBidentate = h.plip_bidentate || (h.motifs || "").includes("hinge:2/2");
      const dcVal = h.boltz ? parseFloat(h.boltz.centroid_dist) : NaN;
      const isOffSite = Number.isFinite(dcVal) && dcVal > 6.0;

      const badges = [];
      if (isCtrl) {
        badges.push(`<span class="badge b-ctrl">阳性对照</span>`);
      } else {
        if (isBidentate) badges.push(`<span class="badge b-hinge">双齿铰链</span>`);
        badges.push(`<span class="badge ${h.pains_clean ? "b-clean" : "b-warn"}">${h.pains_clean ? "Clean" : "Alert"}</span>`);
        if (isOffSite) badges.push(`<span class="badge b-danger">Boltz异位</span>`);
      }

      const metrics = [];
      if (!isCtrl) {
        metrics.push(`<span class="metric metric-primary" title="Vina 亲和力均值 (kcal/mol)"><i>Aff</i><b>${escHtml(h.affinity || "—")}</b></span>`);
      }
      if (h.boltz && h.boltz.binder_prob) {
        metrics.push(`<span class="metric" title="Boltz-2 结合概率"><i>p_bind</i><b class="v-accent">${escHtml(h.boltz.binder_prob)}</b></span>`);
      }
      if (Number.isFinite(dcVal)) {
        const cls = dcVal <= 2.5 ? "v-good" : (dcVal <= 6.0 ? "v-mid" : "v-bad");
        metrics.push(`<span class="metric" title="Boltz 构象与对接位点距离"><i>dC</i><b class="${cls}">${dcVal.toFixed(2)}Å</b></span>`);
      }
      if (!isCtrl) {
        if (h.cnn_score) metrics.push(`<span class="metric" title="GNINA CNN 分数"><i>CNN</i><b>${escHtml(h.cnn_score)}</b></span>`);
        if (h.ecr) metrics.push(`<span class="metric" title="ECR 复合分"><i>ECR</i><b>${escHtml(h.ecr)}</b></span>`);
      }

      const rankTag = isCtrl ? "CTRL" : `#${escHtml(h.rank)}`;
      div.innerHTML = `
        <div class="card-top">
          <div class="card-name"><span class="rank-chip${isCtrl ? " ctrl" : ""}">${rankTag}</span><span class="name-text">${escHtml(h.name)}</span></div>
          <div class="card-actions">
            <button type="button" class="star-btn ${starred ? "starred" : ""}" title="加入/移出 MD 候选" aria-label="加入或移出 MD 候选">${starred ? "★" : "☆"}</button>
          </div>
        </div>
        <div class="card-badges">${badges.join("")}</div>
        <div class="card-metrics">${metrics.join("")}</div>
      `;
      div.querySelector(".star-btn").onclick = (ev) => {
        ev.stopPropagation();
        toggleShortlist(h.ligand_id);
      };
      div.onclick = () => selectFromUser(h.key);
      frag.appendChild(div);
    }
    container.appendChild(frag);
    if (empty) empty.hidden = filtered.length > 0;
    updateShortlistCount();
    updateActiveCard();
  }

  // Selection-only refresh: never rebuild the whole list just to move the highlight.
  // The 2D thumbnail lives on the active card only, so the list stays compact.
  function updateActiveCard() {
    const cards = document.querySelectorAll("#ligList .card");
    const h = hits.find(x => x.key === state.selectedKey);
    let active = null;
    for (const c of cards) {
      const on = c.dataset.key === state.selectedKey;
      c.classList.toggle("active", on);
      if (on) active = c;
      const box = c.querySelector(".mol2d-card");
      if (on && h && h.svg2d && !box) {
        const div = document.createElement("div");
        div.className = "mol2d mol2d-card";
        div.innerHTML = h.svg2d;
        c.appendChild(div);
      } else if (!on && box) {
        box.remove();
      }
    }
    if (active && active.scrollIntoView) {
      active.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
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

  function renderDetail(h) {
    document.getElementById("detailTitle").textContent = h.name || h.ligand_id;
    const isCtrl = h.kind === "control";
    document.getElementById("detailSub").textContent = isCtrl
      ? `阳性对照 · ID ${h.ligand_id} · Boltz-2 共折叠参考`
      : `Rank #${h.rank} · ID ${h.ligand_id} · Cluster #${h.cluster_id || "—"} (${h.is_cluster_rep ? "簇代表" : "成员"}) · ${h.pose_fmt ? h.pose_fmt.toUpperCase() : "SDF"}`;
    updateStarButton(h);

    const blocks = [];

    // Key numbers first: four tiles so the decision-relevant values are readable
    // without scanning the full metric grid below.
    if (!isCtrl) {
      const b0 = h.boltz || {};
      const pb0 = parseFloat(b0.binder_prob);
      const pbCls0 = Number.isFinite(pb0) ? (pb0 >= 0.4 ? "v-good" : (pb0 >= 0.25 ? "v-mid" : "")) : "";
      const tiles = [
        `<div class="tile"><span class="tile-label">Vina 亲和力</span><span class="tile-value">${escHtml(h.affinity || "—")}<span class="tile-unit">kcal/mol</span></span><span class="tile-note">± ${escHtml(h.aff_std || "—")}</span></div>`,
        `<div class="tile"><span class="tile-label">GNINA CNN</span><span class="tile-value">${escHtml(h.cnn_score || "—")}</span><span class="tile-note">CNNaff ${escHtml(h.cnn_affinity || "—")}</span></div>`,
        `<div class="tile"><span class="tile-label">ECR 排名</span><span class="tile-value">#${escHtml(h.ecr_rank || h.rank || "—")}</span><span class="tile-note">ECR ${escHtml(h.ecr || "—")}</span></div>`,
      ];
      if (b0.binder_prob) {
        tiles.push(`<div class="tile"><span class="tile-label">Boltz p_bind</span><span class="tile-value ${pbCls0}">${escHtml(b0.binder_prob)}</span><span class="tile-note">logIC50 ${escHtml(b0.log_ic50 || "—")}</span></div>`);
      } else {
        tiles.push(`<div class="tile"><span class="tile-label">构象应变</span><span class="tile-value">${escHtml(h.strain || "—")}<span class="tile-unit">kcal/mol</span></span><span class="tile-note">${escHtml(h.strain_method || "—")}</span></div>`);
      }
      blocks.push(`<div class="tiles">${tiles.join("")}</div>`);
    }

    if (h.svg2d) {
      blocks.push(`
        <div class="sec">
          <h2>二维结构<span class="sec-meta">${h.svg2d_kind === "pose" ? "对接构象" : "SMILES 重建"}</span></h2>
          <div class="mol2d mol2d-detail">${h.svg2d}</div>
        </div>
      `);
    }

    if (!isCtrl) {
      const pbTxt = h.posebusters_ok === "1" || h.posebusters_ok === "True" ? '<span class="v-good">PASS</span>' : escHtml(h.posebusters_ok || "—");
      const gateTxt = h.geom_gate === "PASS" ? '<span class="v-good">PASS</span>' : escHtml(h.geom_gate || "—");
      blocks.push(`
        <div class="sec">
          <h2>核心对接与打分指标</h2>
          <div class="kv-grid">
            <div class="kv"><span>Vina Affinity Mean ± Std</span><strong>${escHtml(h.affinity || "—")} ± ${escHtml(h.aff_std || "—")} kcal/mol</strong></div>
            <div class="kv"><span>Seed RMSD</span><strong>${escHtml(h.pose_rmsd || "—")} Å</strong></div>
            <div class="kv"><span>GNINA CNN_Score</span><strong>${escHtml(h.cnn_score || "—")}</strong></div>
            <div class="kv"><span>GNINA CNN_Affinity</span><strong>${escHtml(h.cnn_affinity || "—")}</strong></div>
            <div class="kv"><span>ECR Score / Rank</span><strong>${escHtml(h.ecr || "—")} (#${escHtml(h.ecr_rank || h.rank)})</strong></div>
            <div class="kv"><span>Anchor Match Ratio</span><strong>${escHtml(h.anchor_ratio || "—")}</strong></div>
            <div class="kv"><span>Strain Energy (${escHtml(h.strain_method || "—")})</span><strong>${escHtml(h.strain || "—")} kcal/mol</strong></div>
            <div class="kv"><span>PoseBusters / 几何门控</span><strong>${pbTxt} / ${gateTxt}</strong></div>
            <div class="kv"><span>LE / LLE / SILE</span><strong>${escHtml(h.le || "—")} / ${escHtml(h.lle || "—")} / ${escHtml(h.sile || "—")}</strong></div>
            <div class="kv"><span>Track / TCM Track</span><strong>${escHtml(h.track || "—")} / ${escHtml(h.tcm_track || "—")}</strong></div>
          </div>
        </div>
      `);
    }

    if (h.boltz && (h.boltz.binder_prob || h.boltz.ligand_iptm)) {
      const b = h.boltz;
      const dc = parseFloat(b.centroid_dist);
      const dcCls = Number.isFinite(dc) ? (dc <= 2.5 ? "v-good" : (dc <= 6.0 ? "v-mid" : "v-bad")) : "";
      const dcNote = Number.isFinite(dc) ? (dc <= 2.5 ? " (口袋内高度重合)" : (dc <= 6.0 ? " (局部偏移)" : " (⚠ 远离对接口袋)")) : "";
      const pb = parseFloat(b.binder_prob);
      const pbCls = Number.isFinite(pb) ? (pb >= 0.4 ? "v-good" : (pb >= 0.25 ? "v-mid" : "")) : "";

      let ctrlTbl = "";
      if (controls.length) {
        const rowsHtml = controls.map(c => {
          const cb = c.boltz || {};
          return `<tr><td>${escHtml(c.name.split("_CID")[0])}</td><td>${escHtml(cb.ligand_iptm || "—")}</td><td>${escHtml(cb.binder_prob || "—")}</td><td>${escHtml(cb.log_ic50 || "—")}</td></tr>`;
        }).join("");
        ctrlTbl = `
          <div style="margin-top:8px;color:var(--muted);font-size:11px;">阳性对照基准对比 (${controls.length} 项):</div>
          <table class="mini-tbl">
            <thead><tr><th>对照分子</th><th>ipTM</th><th>p_bind</th><th>logIC50</th></tr></thead>
            <tbody>${rowsHtml}</tbody>
          </table>`;
      }

      blocks.push(`
        <div class="sec">
          <h2>Boltz-2 正交共折叠与亲和力</h2>
          <div class="kv-grid">
            <div class="kv"><span>结合概率 p_bind</span><strong class="${pbCls}">${escHtml(b.binder_prob || "—")}</strong></div>
            <div class="kv"><span>预测 log10(IC50 μM)</span><strong>${escHtml(b.log_ic50 || "—")}</strong></div>
            <div class="kv"><span>Ligand ipTM / Confidence</span><strong>${escHtml(b.ligand_iptm || "—")} / ${escHtml(b.confidence || "—")}</strong></div>
            <div class="kv"><span>Complex pLDDT / Cα RMSD</span><strong>${escHtml(b.complex_plddt || "—")} / ${escHtml(b.ca_rmsd || "—")} Å</strong></div>
            <div class="kv"><span>与对接质心距离 dC</span><strong class="${dcCls}">${escHtml(b.centroid_dist || "—")} Å${dcNote}</strong></div>
            <div class="kv"><span>与对接 Heavy RMSD</span><strong>${escHtml(b.dock_rmsd || "—")} Å</strong></div>
          </div>
          ${ctrlTbl}
        </div>
      `);
    }

    if (h.cross_val && h.cross_val.secondary_affinity) {
      const cv = h.cross_val;
      const spread = parseFloat(cv.affinity_spread);
      const spCls = Number.isFinite(spread) ? (spread <= 1.0 ? "v-good" : "v-mid") : "";
      blocks.push(`
        <div class="sec">
          <h2>跨构象交叉验证 (${escHtml(cv.secondary_label || "Secondary")})</h2>
          <div class="kv-grid">
            <div class="kv"><span>${escHtml(cv.secondary_label)} Affinity / Rank</span><strong>${escHtml(cv.secondary_affinity)} kcal/mol (#${escHtml(cv.secondary_ecr_rank || "—")})</strong></div>
            <div class="kv"><span>Affinity Spread (ΔAff)</span><strong class="${spCls}">${escHtml(cv.affinity_spread || "—")} kcal/mol (${cv.consistent === "True" ? "一致" : "波动"})</strong></div>
            <div class="kv"><span>${escHtml(cv.secondary_label)} GNINA CNN</span><strong>${escHtml(cv.secondary_cnn || "—")}</strong></div>
            <div class="kv"><span>双构象均保持双齿铰链</span><strong>${cv.bidentate_all_runs === "True" ? '<span class="v-good">✓ 是</span>' : (cv.bidentate_any_run === "True" ? '<span class="v-mid">仅单构象</span>' : "否")}</strong></div>
          </div>
          ${cv.secondary_motif ? `<div class="sub" style="margin-top:5px;">次构象 Motif: ${escHtml(cv.secondary_motif)}</div>` : ""}
        </div>
      `);
    }

    if (!isCtrl) {
      const contacts = h.contacts || [];
      const contactHtml = contacts.map(c => {
        let cls = "c-hydro";
        let label = "疏水";
        if (c.type === "hbond") {
          const isHinge = (c.residue || "").startsWith("GLU179:") || (c.residue || "").startsWith("MET181:");
          cls = isHinge ? "c-hinge" : "c-hbond";
          label = isHinge ? "铰链氢键" : "氢键";
        } else if (c.type === "pi_stacking") {
          cls = "c-pi"; label = "π-π 堆积";
        } else if (c.type === "salt_bridge") {
          cls = "c-salt"; label = "盐桥";
        } else if (c.type === "halogen") {
          cls = "c-hal"; label = "卤键";
        } else if (c.type === "pi_cation") {
          cls = "c-hal"; label = "π-阳离子";
        }
        const ang = c.angle != null ? `, ${c.angle}°` : "";
        return `<div class="contact-item ${cls}"><span><b>${label}</b> · ${escHtml(c.residue)} ${escHtml(c.detail || "")}</span><span>${escHtml(c.distance)} Å${ang}</span></div>`;
      }).join("") || `<div class="sub">统计摘要: HBond=${escHtml(h.plip_hbonds || h.plip_hbond || "0")}, 疏水=${escHtml(h.plip_hydrophobic || "0")}, π/盐桥=${escHtml(h.plip_pi_salt || "0")} (未提取到 3D 坐标明细)</div>`;

      blocks.push(`
        <div class="sec">
          <h2>关键锚点与 PLIP 相互作用 (${contacts.length} 项)</h2>
          <div class="pill-row">
            <span class="badge ${h.plip_bidentate ? "b-hinge" : "b-cat"}">${h.plip_bidentate ? "✓ 双齿铰链命中" : "单侧/非双齿"}</span>
            <span class="badge b-cat">Anchor HBond: ${escHtml(h.plip_hbond || "0")}</span>
            ${h.plip_motif_score ? `<span class="badge b-cat">Motif Score: ${escHtml(h.plip_motif_score)}</span>` : ""}
          </div>
          ${h.motifs ? `<div class="sub" style="margin-bottom:6px;">${escHtml(h.motifs)}</div>` : ""}
          ${contactHtml}
        </div>
      `);
    }

    const alertColor = h.pains_clean ? "var(--green)" : "var(--amber)";
    blocks.push(`
      <div class="sec">
        <h2>结构警报、化学标识与 SMILES</h2>
        <div style="margin-bottom:6px;font-size:11.5px;color:${alertColor};word-break:break-word;">
          Alerts: ${escHtml(h.alerts || "Clean (无结构警报)")}
        </div>
        ${h.inchikey ? `<div class="sub">InChIKey: <code>${escHtml(h.inchikey)}</code></div>` : ""}
        <div class="smiles-box" id="smilesBox">${escHtml(h.smiles || "—")}</div>
        <div style="margin-top:6px;display:flex;gap:6px;">
          <button type="button" class="btn btn-sm" id="btnCopySmiles">复制 SMILES</button>
        </div>
      </div>
    `);

    document.getElementById("detailBody").innerHTML = blocks.join("");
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
        if (dx * dx + dy * dy + dz * dz <= r2) {
          resSet.add(ra.resi);
          break;
        }
      }
    }
    return Array.from(resSet);
  }

  function updateReceptorAndOverlays(h) {
    if (!viewer) return;
    const anchorSet = new Set();
    for (const a of anchors) anchorSet.add(a.resi);

    if (recModel) {
      const baseStyle = { cartoon: { color: "#64748b", opacity: 0.76 } };
      const stickBase = { cartoon: { color: "#64748b", opacity: 0.76 } };
      if (!state.recBaseStyled) {
        viewer.setStyle({ model: recModel }, baseStyle);
        state.recBaseStyled = true;
      }

      const wantPocket = document.getElementById("showPocket").checked;
      let nextStyled = [];
      if (wantPocket) {
        const refTarget = ligModel || boltzModel;
        let nearResis = [];
        if (refTarget) {
          const cacheKey = (h && h.key ? h.key : "") + "|" + (boltzModel ? "b" : "l");
          if (state.pocketCache.has(cacheKey)) {
            nearResis = state.pocketCache.get(cacheKey);
          } else {
            nearResis = getResisNearModel(recModel, refTarget, 5.0);
            state.pocketCache.set(cacheKey, nearResis);
          }
        }
        const hlResis = [];
        for (const a of anchors) hlResis.push(a.resi);
        for (const r of (h.highlights || [])) hlResis.push(r.resi);
        for (const c of (h.contacts || [])) {
          const p = parseResiToken(c.residue);
          if (p) hlResis.push(p.resi);
        }
        const uniqHl = Array.from(new Set(hlResis));
        const contactOnly = uniqHl.filter(r => !anchorSet.has(r));
        const anchorResis = Array.from(anchorSet);
        nextStyled = Array.from(new Set([...nearResis, ...contactOnly, ...anchorResis]));
      }

      // Reset only the residues we ever touched (prev ∪ next), never the whole receptor:
      // a global setStyle rebuilds cartoon geometry for every atom on each selection.
      const touched = Array.from(new Set([...state.prevStyledResis, ...nextStyled]));
      if (touched.length) viewer.setStyle({ model: recModel, resi: touched }, baseStyle);

      if (wantPocket) {
        const refTarget = ligModel || boltzModel;
        let nearResis = [];
        if (refTarget) {
          const cacheKey = (h && h.key ? h.key : "") + "|" + (boltzModel ? "b" : "l");
          nearResis = state.pocketCache.get(cacheKey) || [];
        }
        const hlResis = [];
        for (const a of anchors) hlResis.push(a.resi);
        for (const r of (h.highlights || [])) hlResis.push(r.resi);
        for (const c of (h.contacts || [])) {
          const p = parseResiToken(c.residue);
          if (p) hlResis.push(p.resi);
        }
        const uniqHl = Array.from(new Set(hlResis));
        const contactOnly = uniqHl.filter(r => !anchorSet.has(r));
        const anchorResis = Array.from(anchorSet);
        if (nearResis.length) {
          viewer.addStyle(
            { model: recModel, resi: nearResis },
            { ...stickBase, stick: { colorscheme: "amino", radius: 0.13 } }
          );
        }
        if (contactOnly.length) {
          viewer.addStyle(
            { model: recModel, resi: contactOnly },
            { ...stickBase, stick: { colorscheme: "whiteCarbon", radius: 0.15 } }
          );
        }
        if (anchorResis.length) {
          viewer.addStyle(
            { model: recModel, resi: anchorResis },
            { ...stickBase, stick: { colorscheme: "yellowCarbon", radius: 0.22 } }
          );
        }
      }
      state.prevStyledResis = nextStyled;
    }

    if (ligModel) {
      const dChk = document.getElementById("showDocked");
      const showDocked = !dChk || dChk.checked;
      if (dChk && dChk.parentElement) dChk.parentElement.classList.toggle("on", showDocked);
      ligModel.setStyle({}, showDocked ? { stick: { colorscheme: "greenCarbon", radius: 0.23 } } : {});
      if (showDocked && typeof ligModel.show === "function") ligModel.show();
      if (!showDocked && typeof ligModel.hide === "function") ligModel.hide();
    }

    if (refModel) {
      const refChk = document.getElementById("showCocrystal");
      const showRef = refChk.checked;
      if (refChk.parentElement) refChk.parentElement.classList.toggle("on", showRef);
      refModel.setStyle({}, showRef ? { stick: { color: "#f472b6", radius: 0.16, opacity: 0.75 } } : {});
      if (showRef && typeof refModel.show === "function") refModel.show();
      if (!showRef && typeof refModel.hide === "function") refModel.hide();
    }

    const bChk = document.getElementById("showBoltzPose");
    const bWrap = document.getElementById("wrapBoltzPose");
    const bLbl = document.getElementById("boltzPoseLabel");
    if (bChk && bWrap) {
      if (!boltzModel) {
        bChk.disabled = true;
        bWrap.classList.add("disabled");
        bWrap.classList.remove("on");
        if (bLbl) bLbl.textContent = "Boltz-2 构象 (无)";
      } else {
        const showBoltz = bChk.checked;
        const dcVal = parseFloat(h && h.boltz && h.boltz.centroid_dist);
        bChk.disabled = false;
        bWrap.classList.remove("disabled");
        bWrap.classList.toggle("on", showBoltz);
        if (bLbl) {
          bLbl.textContent = Number.isFinite(dcVal) && dcVal > 6.0 ? "Boltz-2 构象 (异位)" : "Boltz-2 构象";
        }
        boltzModel.setStyle(
          {},
          showBoltz
            ? { stick: { colorscheme: "cyanCarbon", radius: 0.20 }, sphere: { colorscheme: "cyanCarbon", scale: 0.22 } }
            : {}
        );
        if (showBoltz && typeof boltzModel.show === "function") boltzModel.show();
        if (!showBoltz && typeof boltzModel.hide === "function") boltzModel.hide();
      }
    }
  }

  function applyAnchorLabels() {
    for (const l of state.anchorLabels) { try { viewer.removeLabel(l); } catch (_) {} }
    state.anchorLabels = [];
    if (!state.showLabels || !recModel) return;
    const bgLabel = state.lightTheme ? "rgba(255,255,255,0.82)" : "rgba(15,20,32,0.78)";
    const fgLabel = state.lightTheme ? "#0f172a" : "#fde68a";
    for (const a of anchors) {
      const sel = a.chain ? { chain: a.chain, resi: a.resi, atom: "CA" } : { resi: a.resi, atom: "CA" };
      const atoms = recModel.selectedAtoms(sel);
      if (atoms && atoms.length) {
        state.anchorLabels.push(viewer.addLabel(a.label, {
          position: { x: atoms[0].x, y: atoms[0].y, z: atoms[0].z },
          fontSize: 11,
          fontColor: fgLabel,
          backgroundColor: bgLabel,
          backgroundOpacity: 0.78,
          borderThickness: 0,
        }));
      }
    }
  }

  function clearContactOverlays() {
    for (const l of state.contactLabels) { try { viewer.removeLabel(l); } catch (_) {} }
    state.contactLabels = [];
    viewer.removeAllShapes();
  }

  function drawMolecule3D(h) {
    if (!viewer) return;
    if (ligModel) { viewer.removeModel(ligModel); ligModel = null; }
    if (boltzModel) { viewer.removeModel(boltzModel); boltzModel = null; }
    clearContactOverlays();

    if (h.pose_text) {
      ligModel = viewer.addModel(h.pose_text, h.pose_fmt || "sdf");
      viewer.setStyle({ model: ligModel }, { stick: { colorscheme: "greenCarbon", radius: 0.24 } });
    }
    if (h.boltz_pose_pdb) {
      boltzModel = viewer.addModel(h.boltz_pose_pdb, "pdb");
    }

    updateReceptorAndOverlays(h);

    const anchorKey = (state.showLabels ? "1" : "0") + (state.lightTheme ? "L" : "D");
    if (anchorKey !== state.anchorLabelsKey) {
      state.anchorLabelsKey = anchorKey;
      applyAnchorLabels();
    }

    if (state.showContacts && h.contacts && h.contacts.length) {
      const bgDist = state.lightTheme ? "rgba(255,255,255,0.82)" : "rgba(15,20,32,0.72)";
      const drawable = h.contacts.filter(c => c.p_coords && c.l_coords && c.type !== "hydrophobic");
      // Keep every dashed line, but label only the closest contacts: a dozen
      // overlapping labels in one pocket are unreadable and each label is rebuilt
      // on every selection.
      const byDist = drawable.slice().sort((a, b) => numVal(a.distance, 99) - numVal(b.distance, 99));
      const labelled = new Set(byDist.slice(0, 10));
      for (const c of drawable) {
        const col = contactColor(c.type);
        viewer.addCylinder({
          start: { x: c.p_coords[0], y: c.p_coords[1], z: c.p_coords[2] },
          end: { x: c.l_coords[0], y: c.l_coords[1], z: c.l_coords[2] },
          radius: 0.065,
          dashed: true,
          dashLength: 0.25,
          gapLength: 0.15,
          color: col,
        });
        if (!labelled.has(c)) continue;
        state.contactLabels.push(viewer.addLabel(`${c.residue} ${c.distance}Å`, {
          position: {
            x: (c.p_coords[0] + c.l_coords[0]) / 2,
            y: (c.p_coords[1] + c.l_coords[1]) / 2,
            z: (c.p_coords[2] + c.l_coords[2]) / 2,
          },
          fontSize: 10,
          fontColor: col,
          backgroundColor: bgDist,
          backgroundOpacity: 0.75,
          borderThickness: 0,
        }));
      }
    }

    if (state.showSurface && !bundle.box_center) toggleSurface(true);
    // Switching molecules keeps the camera so poses can be compared in place.
    // An animated zoomTo re-renders every frame for ~320 ms, which is the single
    // most expensive thing this page can do on software GL / integrated GPUs.
    const focusTarget = ligModel || boltzModel;
    const autoZoom = document.getElementById("autoZoom");
    if (focusTarget && autoZoom && autoZoom.checked) {
      viewer.zoomTo({ model: focusTarget }, 0);
    }
    viewer.render();
    if (!state.firstRenderDone) {
      state.firstRenderDone = true;
      const ld = document.getElementById("viewerLoading");
      if (ld) ld.hidden = true;
    }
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
      if (!pocketResis.length) {
        pocketResis = getResisNearModel(recModel, ligModel || boltzModel || refModel, 6.5);
      }
      if (pocketResis.length) {
        const sel = { model: recModel, hetflag: false, resi: pocketResis };
        const res = viewer.addSurface(
          $3Dmol.SurfaceType.VDW,
          { opacity: 0.42, color: state.lightTheme ? "#94a3b8" : "#cbd5e1" },
          sel
        );
        if (res && typeof res.then === "function") {
          res.then(() => {
            if (myGen !== surfGen || !state.showSurface) {
              viewer.removeAllSurfaces();
            }
            viewer.render();
          });
        }
      }
    }
    viewer.render();
  }

  function zoomPocket(durationMs) {
    if (!viewer) return;
    const dur = Number.isFinite(durationMs) ? durationMs : 320;
    // Frame the pose itself: zooming to the anchor residues alone cropped part of the
    // ligand on several hits. The 5 Å pocket and the anchors surround the pose anyway.
    const focus = ligModel || boltzModel;
    if (focus) {
      viewer.zoomTo({ model: focus }, dur);
    } else if (anchors.length && recModel) {
      const resis = anchors.map(a => a.resi);
      viewer.zoomTo({ model: recModel, resi: resis }, dur);
    } else {
      viewer.zoomTo();
    }
  }

  function applySelect(key) {
    const h = hits.find(x => x.key === key) || hits[0];
    if (!h) return;
    state.selectedKey = h.key;
    updateActiveCard();
    renderDetail(h);
    drawMolecule3D(h);
    syncHash(h.key);
    const dcStr = h.boltz && h.boltz.centroid_dist ? ` | dC=${h.boltz.centroid_dist}Å` : "";
    const pbindStr = h.boltz && h.boltz.binder_prob ? ` | p_bind=${h.boltz.binder_prob}` : "";
    document.getElementById("statusText").textContent =
      `${h.ligand_id} | Aff=${h.affinity || "—"}${pbindStr}${dcStr} | ${h.motifs || (h.kind === "control" ? "阳性对照" : "无 motif")}`;
  }

  // Coalesce bursts (arrow-key scrolling, rapid clicks) into one render per frame:
  // every intermediate selection would otherwise queue a full 3D redraw. The timeout
  // fallback matters when frames are starved (software GL, background tab) - rAF
  // alone can then delay the update indefinitely.
  function requestSelect(key) {
    state.pendingKey = key;
    if (state.selectScheduled) return;
    state.selectScheduled = true;
    let done = false;
    const flush = () => {
      if (done) return;
      done = true;
      state.selectScheduled = false;
      const k = state.pendingKey;
      state.pendingKey = null;
      if (k != null) applySelect(k);
    };
    if (typeof requestAnimationFrame === "function") requestAnimationFrame(flush);
    setTimeout(flush, 60);
  }

  function selectHitByKey(key) {
    requestSelect(key);
  }

  // A user-driven selection also brings the 3D panel forward on narrow screens,
  // where the three panels are shown one at a time.
  function selectFromUser(key) {
    requestSelect(key);
    if (isMobile()) setMobileTab("viewer");
  }

  function exportShortlistCsv() {
    const selected = hits.filter(h => state.shortlist.has(h.ligand_id));
    if (!selected.length) {
      alert("MD 候选篮为空，请先点击卡片上的 ☆ 或右侧加入按钮选择分子。");
      return;
    }
    const cols = ["Rank", "Ligand_ID", "Ligand_Name", "Affinity", "CNN_Score", "ECR_Score", "Boltz_p_bind", "Boltz_logIC50", "Boltz_dC_A", "SMILES"];
    const lines = [cols.join(",")];
    for (const h of selected) {
      const b = h.boltz || {};
      const row = [h.rank, h.ligand_id, h.name, h.affinity, h.cnn_score, h.ecr, b.binder_prob || "", b.log_ic50 || "", b.centroid_dist || "", h.smiles]
        .map(v => '"' + String(v == null ? "" : v).replace(/"/g, '""') + '"');
      lines.push(row.join(","));
    }
    const blob = new Blob(["\ufeff" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "md_shortlist.csv";
    a.click();
  }

  // Event bindings
  document.getElementById("searchBox").addEventListener("input", renderList);
  document.getElementById("catFilter").addEventListener("change", renderList);
  document.getElementById("sortSelect").addEventListener("change", renderList);
  document.getElementById("painsFilter").addEventListener("change", renderList);
  document.getElementById("bidentateOnly").addEventListener("change", renderList);
  document.getElementById("repOnly").addEventListener("change", renderList);
  document.getElementById("boltzOnly").addEventListener("change", renderList);
  document.getElementById("btnResetFilters").onclick = () => {
    document.getElementById("searchBox").value = "";
    document.getElementById("catFilter").value = "all";
    document.getElementById("sortSelect").value = "default";
    for (const id of ["painsFilter", "bidentateOnly", "repOnly", "boltzOnly"]) {
      const el = document.getElementById(id);
      if (el) el.checked = false;
    }
    renderList();
    document.getElementById("statusText").textContent = "已重置全部筛选条件";
  };
  document.getElementById("btnDetailStar").onclick = () => {
    const h = hits.find(x => x.key === state.selectedKey);
    if (h) toggleShortlist(h.ligand_id);
  };
  document.getElementById("btnExportCsv").onclick = exportShortlistCsv;
  document.getElementById("btnCopyIds").onclick = () => {
    const ids = Array.from(state.shortlist).join(", ");
    if (!ids) return;
    navigator.clipboard && navigator.clipboard.writeText(ids).then(() => {
      document.getElementById("statusText").textContent = "已复制 MD 候选 ID: " + ids;
    }).catch(() => {});
  };
  document.getElementById("btnClearShortlist").onclick = () => {
    state.shortlist.clear();
    persistShortlist();
    renderList();
    const h = hits.find(x => x.key === state.selectedKey);
    if (h) updateStarButton(h);
  };

  document.addEventListener("keydown", (ev) => {
    const tag = (ev.target && ev.target.tagName || "").toLowerCase();
    const typing = tag === "input" || tag === "select" || tag === "textarea";
    if (ev.key === "Escape") {
      if (helpOpen()) { closeHelp(); ev.preventDefault(); return; }
      const sb = document.getElementById("searchBox");
      if (sb && sb.value) { sb.value = ""; renderList(); ev.preventDefault(); }
      return;
    }
    if (typing) return;
    if (ev.key === "?" || (ev.key === "/" && ev.shiftKey)) {
      ev.preventDefault();
      openHelp();
      return;
    }
    if (ev.key === "/") {
      ev.preventDefault();
      const sb = document.getElementById("searchBox");
      if (sb) sb.focus();
      return;
    }
    const filtered = getFilteredHits();
    if (!filtered.length) return;
    const idx = filtered.findIndex(x => x.key === state.selectedKey);
    if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
      ev.preventDefault();
      const next = ev.key === "ArrowDown"
        ? Math.min(filtered.length - 1, Math.max(0, idx) + 1)
        : Math.max(0, (idx < 0 ? 0 : idx) - 1);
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

  // ---- restore preferences + deep link before the first render ----
  applyUi(loadUi());
  {
    const hashKey = keyFromHash();
    if (hashKey && hits.some(x => x.key === hashKey)) state.selectedKey = hashKey;
  }
  for (const id of ["catFilter", "sortSelect", "painsFilter", "bidentateOnly", "repOnly", "boltzOnly", "autoZoom"]) {
    const el = document.getElementById(id);
    if (el) el.addEventListener("change", saveUi);
  }

  // ---- mobile tab bar ----
  {
    const bar = document.querySelector(".tabbar");
    if (bar) {
      bar.addEventListener("click", (ev) => {
        const b = ev.target.closest("button[data-tab]");
        if (b) setMobileTab(b.dataset.tab);
      });
      setMobileTab(document.body.dataset.mobileTab || "list");
    }
  }

  // ---- help modal ----
  {
    const btnHelp = document.getElementById("btnHelp");
    const btnClose = document.getElementById("btnHelpClose");
    const modal = document.getElementById("helpModal");
    if (btnHelp) btnHelp.onclick = openHelp;
    if (btnClose) btnClose.onclick = closeHelp;
    if (modal) modal.addEventListener("click", (ev) => { if (ev.target === modal) closeHelp(); });
  }

  // ---- 3D interaction hint: dismiss on first interaction, remember it ----
  {
    const hint = document.getElementById("viewerHint");
    if (hint) {
      let dismissed = false;
      try { dismissed = localStorage.getItem(hintKey) === "1"; } catch (_) {}
      const hide = (persist) => {
        hint.hidden = true;
        if (persist) { try { localStorage.setItem(hintKey, "1"); } catch (_) {} }
      };
      if (dismissed) hint.hidden = true;
      const vp = document.getElementById("viewport");
      if (vp) {
        vp.addEventListener("pointerdown", () => hide(true), { once: true });
        vp.addEventListener("wheel", () => hide(true), { once: true, passive: true });
      }
      setTimeout(() => hide(false), 9000);
    }
  }

  renderList();

  // WebGL probe & 3Dmol init
  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl2") || canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
  if (!gl || typeof $3Dmol === "undefined") {
    const box = document.getElementById("webglAlert");
    box.style.display = "block";
    box.textContent = webglErr;
    if (hits.length > 0) renderDetail(hits[0]);
    return;
  }

  if (typeof $3Dmol.setSyncSurface === "function") $3Dmol.setSyncSurface(true);
  viewer = $3Dmol.createViewer("viewport", { backgroundColor: "#0f1420" });
  const recRaw = document.getElementById("recData").textContent || "";
  if (recRaw.trim()) recModel = viewer.addModel(recRaw, recFmt);
  const refRaw = document.getElementById("cocrystalData").textContent || "";
  if (refRaw.trim()) refModel = viewer.addModel(refRaw, refFmt);

  document.getElementById("showDocked").onchange = () => {
    const h = hits.find(x => x.key === state.selectedKey) || {};
    updateReceptorAndOverlays(h);
    viewer.render();
  };
  document.getElementById("showCocrystal").onchange = () => {
    const h = hits.find(x => x.key === state.selectedKey) || {};
    updateReceptorAndOverlays(h);
    viewer.render();
  };
  document.getElementById("showBoltzPose").onchange = (e) => {
    const h = hits.find(x => x.key === state.selectedKey) || {};
    updateReceptorAndOverlays(h);
    if (!boltzModel) {
      document.getElementById("statusText").textContent = "当前分子无 Boltz-2 构象";
    } else if (e.currentTarget.checked) {
      const dcVal = parseFloat(h.boltz && h.boltz.centroid_dist);
      if (ligModel && Number.isFinite(dcVal) && dcVal > 5.0) {
        viewer.zoomTo({ model: [ligModel, boltzModel] }, 350);
      }
      const nAtoms = boltzModel.selectedAtoms({}).length;
      document.getElementById("statusText").textContent = `已显示 Boltz-2 构象 (${nAtoms} 原子)`;
    } else {
      document.getElementById("statusText").textContent = "已隐藏 Boltz-2 构象";
    }
    viewer.render();
  };
  document.getElementById("showPocket").onchange = (e) => {
    if (e.currentTarget.parentElement) e.currentTarget.parentElement.classList.toggle("on", e.currentTarget.checked);
    const h = hits.find(x => x.key === state.selectedKey) || {};
    updateReceptorAndOverlays(h);
    viewer.render();
  };
  document.getElementById("btnContacts").onclick = (e) => {
    state.showContacts = !state.showContacts;
    e.currentTarget.classList.toggle("on", state.showContacts);
    selectHitByKey(state.selectedKey);
  };
  document.getElementById("btnLabels").onclick = (e) => {
    state.showLabels = !state.showLabels;
    e.currentTarget.classList.toggle("on", state.showLabels);
    selectHitByKey(state.selectedKey);
  };
  document.getElementById("btnSurface").onclick = (e) => {
    state.showSurface = !state.showSurface;
    e.currentTarget.classList.toggle("on", state.showSurface);
    toggleSurface(state.showSurface);
  };
  document.getElementById("btnTheme").onclick = () => {
    state.lightTheme = !state.lightTheme;
    syncThemeUi();
    saveUi();
    requestSelect(state.selectedKey);
    if (state.showSurface) toggleSurface(true);
  };
  document.getElementById("btnSnapshot").onclick = () => {
    try {
      const uri = viewer.pngURI();
      const a = document.createElement("a");
      a.href = uri;
      a.download = (state.selectedKey || "pose") + ".png";
      a.click();
    } catch (_) {}
  };
  document.getElementById("btnZoom").onclick = () => zoomPocket(320);

  // Keep the canvas in sync with its container. Without this the 3D view keeps the
  // size it had at creation, so window resizes and mobile rotation leave a stale,
  // stretched or blank viewport.
  const vpEl = document.getElementById("viewport");
  if (typeof ResizeObserver === "function" && vpEl) {
    let rzTimer = null;
    new ResizeObserver(() => {
      if (rzTimer) clearTimeout(rzTimer);
      rzTimer = setTimeout(() => {
        if (!viewer) return;
        viewer.resize();
        viewer.render();
      }, 60);
    }).observe(vpEl);
  }
  window.addEventListener("resize", () => { if (viewer) viewer.resize(); });

  syncThemeUi();
  if (hits.length > 0) {
    applySelect(state.selectedKey || hits[0].key);
    zoomPocket(0);
  }
})();
