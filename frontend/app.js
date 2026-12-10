let currentPayload = null;
let scatterScreenPts = [];
let scoreTimer = null;
let staticMode = false;
let staticPostsByCreator = new Map();
let staticBaseProfiles = [];
let staticScoredProfiles = [];

const el = (id) => document.getElementById(id);

function parseCSV(text) {
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (ch === '"') { inQuotes = false; }
      else { field += ch; }
    } else {
      if (ch === '"') { inQuotes = true; }
      else if (ch === ",") { row.push(field); field = ""; }
      else if (ch === "\n" || ch === "\r") {
        if (ch === "\r" && text[i + 1] === "\n") i++;
        row.push(field);
        if (row.length > 1 || row[0] !== "") rows.push(row);
        row = [];
        field = "";
      } else { field += ch; }
    }
  }
  if (field !== "" || row.length) { row.push(field); rows.push(row); }
  if (!rows.length) return [];
  const headers = rows[0].map((h) => h.trim());
  return rows.slice(1).map((cols) => {
    const obj = {};
    headers.forEach((h, idx) => { obj[h] = cols[idx] ?? ""; });
    return obj;
  });
}

function median(arr) {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function computeZScores(vals) {
  const mean = vals.reduce((a, b) => a + b, 0) / (vals.length || 1);
  const variance = vals.reduce((a, b) => a + (b - mean) ** 2, 0) / (vals.length || 1);
  const std = Math.sqrt(variance);
  if (std < 1e-12) return vals.map(() => 0);
  return vals.map((v) => (v - mean) / std);
}

function computeModifiedZScoresMAD(vals) {
  const med = median(vals);
  const absDev = vals.map((v) => Math.abs(v - med));
  const mad = median(absDev);
  if (mad < 1e-12) {
    const meanAd = absDev.reduce((a, b) => a + b, 0) / (absDev.length || 1);
    if (meanAd < 1e-12) return vals.map(() => 0);
    return vals.map((v) => (v - med) / (1.253314 * meanAd));
  }
  return vals.map((v) => (0.6745 * (v - med)) / mad);
}

function binaryMetrics(yTrue, yPred) {
  let tp = 0, fp = 0, fn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] && yPred[i]) tp++;
    else if (!yTrue[i] && yPred[i]) fp++;
    else if (yTrue[i] && !yPred[i]) fn++;
  }
  const precision = tp + fp ? tp / (tp + fp) : 0;
  const recall = tp + fn ? tp / (tp + fn) : 0;
  const f1_score = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
  return { tp, fp, fn, precision, recall, f1_score };
}

function engineerPostsInBrowser(rawRows) {
  const byCreator = new Map();
  for (const r of rawRows) {
    const cid = String(r.creator_id);
    if (!byCreator.has(cid)) byCreator.set(cid, []);
    const views = Math.max(1, Number(r.views));
    const likes = Number(r.likes);
    const comments = Number(r.comments);
    byCreator.get(cid).push({
      creator_id: cid,
      post_idx: Number(r.post_idx),
      niche: r.niche || "Custom",
      followers: Number(r.followers) || views,
      views,
      likes,
      comments,
      like_to_view: likes / views,
      comment_to_view: comments / views,
      true_regime: r.true_regime || "",
      is_fraud_ground_truth: r.is_fraud_ground_truth === true || r.is_fraud_ground_truth === "True" || r.is_fraud_ground_truth === "true",
    });
  }

  const profiles = [];
  for (const [cid, list] of byCreator.entries()) {
    list.sort((a, b) => a.post_idx - b.post_idx);
    for (let i = 0; i < list.length; i++) {
      const start = Math.max(0, i - 6);
      const win = list.slice(start, i + 1).map((x) => x.like_to_view);
      if (win.length < 3) { list[i].rolling_7_cv = 0; continue; }
      const m = win.reduce((a, b) => a + b, 0) / win.length;
      const sd = Math.sqrt(win.reduce((a, b) => a + (b - m) ** 2, 0) / win.length);
      list[i].rolling_7_cv = m > 1e-9 ? sd / m : 0;
    }
    const viewsArr = list.map((p) => p.views);
    const ltvArr = list.map((p) => p.like_to_view);
    const ctvArr = list.map((p) => p.comment_to_view);
    const cvArr = list.map((p) => p.rolling_7_cv);
    const medViews = median(viewsArr);
    profiles.push({
      creator_id: cid,
      niche: list[0].niche,
      followers: list[0].followers,
      median_views: medViews,
      log_median_views: Math.log10(Math.max(medViews, 1)),
      median_like_to_view: median(ltvArr),
      min_like_to_view: Math.min(...ltvArr),
      max_like_to_view: Math.max(...ltvArr),
      median_comment_to_view: median(ctvArr),
      min_comment_to_view: Math.min(...ctvArr),
      max_comment_to_view: Math.max(...ctvArr),
      max_rolling_7_cv: Math.max(...cvArr),
      true_regime: list[0].true_regime,
      has_gt: list[0].true_regime !== "",
      is_fraud_ground_truth: list[0].is_fraud_ground_truth,
    });
  }
  staticPostsByCreator = byCreator;
  return profiles;
}

function scoreProfilesInBrowser(profiles, madThreshold, zThreshold, cvCutoff) {
  const sigs = {
    ltv: profiles.map((p) => Math.log1p(p.max_like_to_view * 100)),
    ltv_low: profiles.map((p) => Math.log1p(p.min_like_to_view * 100)),
    ctv: profiles.map((p) => Math.log1p(p.max_comment_to_view * 100)),
    ctv_low: profiles.map((p) => Math.log1p(p.min_comment_to_view * 100)),
    cv: profiles.map((p) => Math.log1p(p.max_rolling_7_cv * 10)),
  };

  const zMap = {};
  const madMap = {};
  for (const k of Object.keys(sigs)) {
    zMap[k] = computeZScores(sigs[k]);
    madMap[k] = computeModifiedZScoresMAD(sigs[k]);
  }

  let flaggedMadCount = 0;
  let flaggedZCount = 0;
  const tierCounts = { "Consistent High-ROI": 0, "Moderate / Emerging": 0, "Flagged / High-Risk": 0 };

  staticScoredProfiles = profiles.map((p, i) => {
    const maxAbsZ = Math.max(...Object.keys(zMap).map((k) => Math.abs(zMap[k][i])));
    const maxAbsMad = Math.max(...Object.keys(madMap).map((k) => Math.abs(madMap[k][i])));
    const flaggedZ = maxAbsZ >= zThreshold;
    const viewBot = madMap.ctv_low[i] <= -2.6 && madMap.cv[i] >= 2.6;
    const pod = madMap.ltv[i] >= madThreshold || madMap.ctv[i] >= madThreshold;
    const extreme = maxAbsMad >= madThreshold + 0.8;
    const flaggedMad = viewBot || pod || extreme;

    if (flaggedZ) flaggedZCount++;
    if (flaggedMad) flaggedMadCount++;

    const highRoi = !flaggedMad && p.max_rolling_7_cv <= cvCutoff && p.median_comment_to_view >= 0.004;
    const roi_tier = flaggedMad ? "Flagged / High-Risk" : highRoi ? "Consistent High-ROI" : "Moderate / Emerging";
    tierCounts[roi_tier]++;

    return {
      ...p,
      max_abs_mad_zscore: maxAbsMad,
      flagged_zscore: flaggedZ,
      flagged_mad: flaggedMad,
      roi_tier,
    };
  });

  const ltvPct = profiles.map((p) => p.max_like_to_view * 100);
  const medLtv = median(ltvPct);
  const madLtv = median(ltvPct.map((v) => Math.abs(v - medLtv))) / 0.6745;

  let benchmark = {};
  if (profiles.length && profiles[0].has_gt) {
    const yTrue = staticScoredProfiles.map((p) => p.is_fraud_ground_truth);
    benchmark = {
      standard_zscore: binaryMetrics(yTrue, staticScoredProfiles.map((p) => p.flagged_zscore)),
      modified_zscore_mad: binaryMetrics(yTrue, staticScoredProfiles.map((p) => p.flagged_mad)),
    };
  }

  return {
    total_profiles: staticScoredProfiles.length,
    flagged_mad_count: flaggedMadCount,
    flagged_zscore_count: flaggedZCount,
    roi_tier_counts: tierCounts,
    benchmark,
    mad_band: {
      low: Math.round(Math.max(0, medLtv - 2.0 * madLtv) * 100) / 100,
      high: Math.round((medLtv + 2.0 * madLtv) * 100) / 100,
      watch: Math.round((medLtv + 3.5 * madLtv) * 100) / 100,
    },
    scatter: staticScoredProfiles,
    niches: [...new Set(staticScoredProfiles.map((p) => p.niche))].sort(),
  };
}

async function loadOverview() {
  let data;
  try {
    const res = await fetch("/api/overview");
    const ctype = res.headers.get("content-type") || "";
    if (res.ok && ctype.includes("application/json")) {
      staticMode = false;
      data = await res.json();
    } else {
      throw new Error("Static fallback");
    }
  } catch {
    staticMode = true;
    const postsTxt = await fetch("../data/creator_posts.csv").then((r) => r.text());
    staticBaseProfiles = engineerPostsInBrowser(parseCSV(postsTxt));
    data = scoreProfilesInBrowser(staticBaseProfiles, 3.5, 3.0, 0.45);
  }
  applyPayload(data);
  populateNiches(data.niches || []);
  await refreshTable();
}

function populateNiches(niches) {
  const sel = el("niche-filter");
  sel.innerHTML = '<option value="all">All Niches</option>';
  niches.forEach((n) => {
    const opt = document.createElement("option");
    opt.value = n;
    opt.textContent = n;
    sel.appendChild(opt);
  });
}

async function rescore() {
  const mad_threshold = parseFloat(el("mad-slider").value);
  const z_threshold = parseFloat(el("z-slider").value);
  const cv_cutoff = parseFloat(el("cv-slider").value);

  el("mad-val").textContent = mad_threshold.toFixed(1);
  el("z-val").textContent = z_threshold.toFixed(1);
  el("cv-val").textContent = cv_cutoff.toFixed(2);

  let data;
  if (staticMode) {
    data = scoreProfilesInBrowser(staticBaseProfiles, mad_threshold, z_threshold, cv_cutoff);
  } else {
    const res = await fetch("/api/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mad_threshold, z_threshold, cv_cutoff }),
    });
    data = await res.json();
  }
  applyPayload(data);
  await refreshTable();
}

function applyPayload(data) {
  currentPayload = data;
  const tiers = data.roi_tier_counts || {};
  el("kpi-total").textContent = data.total_profiles.toLocaleString();
  el("kpi-flagged").textContent = data.flagged_mad_count.toLocaleString();
  el("kpi-z-compare").textContent = `Classical Z-score caught: ${data.flagged_zscore_count}`;

  const madBench = data.benchmark?.modified_zscore_mad;
  if (madBench) {
    el("kpi-f1").textContent = madBench.f1_score.toFixed(3);
    el("kpi-pr").textContent = `P: ${(madBench.precision * 100).toFixed(1)}% · R: ${(madBench.recall * 100).toFixed(1)}%`;
  } else {
    el("kpi-f1").textContent = "Custom CSV";
    el("kpi-pr").textContent = "Unsupervised MAD audit";
  }

  el("kpi-high-roi").textContent = (tiers["Consistent High-ROI"] || 0).toLocaleString();
  el("kpi-moderate").textContent = `Moderate / Emerging: ${(tiers["Moderate / Emerging"] || 0).toLocaleString()}`;

  drawScatter(data);
  drawBenchmarkBars(data.benchmark);
}

function drawScatter(data) {
  const canvas = el("scatter-canvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const pts = data.scatter || [];
  if (!pts.length) return;

  const xs = pts.map((p) => p.log_median_views);
  const ys = pts.map((p) => p.max_like_to_view * 100);
  const minX = Math.min(...xs) - 0.15, maxX = Math.max(...xs) + 0.15;
  const minY = 0, maxY = Math.max(48, ...ys) * 1.1;

  const pad = { l: 46, r: 16, t: 26, b: 36 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const sx = (x) => pad.l + ((x - minX) / (maxX - minX)) * pw;
  const sy = (y) => pad.t + ph - ((y - minY) / (maxY - minY)) * ph;

  const band = data.mad_band;
  if (band) {
    ctx.fillStyle = "rgba(26, 127, 55, 0.10)";
    ctx.fillRect(pad.l, sy(band.high), pw, sy(band.low) - sy(band.high));
    ctx.fillStyle = "rgba(154, 103, 0, 0.09)";
    ctx.fillRect(pad.l, sy(band.watch), pw, sy(band.high) - sy(band.watch));
  }

  ctx.strokeStyle = "#eaeef2";
  ctx.font = "11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  ctx.fillStyle = "#57606a";
  for (let y = 0; y <= 45; y += 10) {
    const py = sy(y);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
    ctx.fillText(`${y}%`, 10, py + 4);
  }
  ctx.fillStyle = "#1f2328";
  ctx.fillText("log10(Median Views)", W / 2 - 48, H - 8);

  scatterScreenPts = [];
  pts.forEach((p) => {
    const px = sx(p.log_median_views);
    const py = sy(p.max_like_to_view * 100);
    scatterScreenPts.push({ px, py, id: p.creator_id });

    ctx.fillStyle = p.flagged_mad
      ? "rgba(207, 34, 46, 0.78)"
      : p.true_regime === "legitimate_viral"
      ? "rgba(26, 127, 55, 0.85)"
      : "rgba(9, 105, 218, 0.42)";
    ctx.beginPath();
    ctx.arc(px, py, p.flagged_mad ? 3.2 : 2.6, 0, Math.PI * 2);
    ctx.fill();
  });

  ctx.fillStyle = "#0969da"; ctx.fillRect(pad.l + 8, 8, 9, 9);
  ctx.fillStyle = "#1f2328"; ctx.fillText("Organic", pad.l + 22, 17);
  ctx.fillStyle = "#1a7f37"; ctx.fillRect(pad.l + 78, 8, 9, 9);
  ctx.fillStyle = "#1f2328"; ctx.fillText("Legit Viral", pad.l + 92, 17);
  ctx.fillStyle = "#cf222e"; ctx.fillRect(pad.l + 162, 8, 9, 9);
  ctx.fillStyle = "#1f2328"; ctx.fillText("Flagged Anomalous", pad.l + 176, 17);
}

function drawBenchmarkBars(benchmark) {
  const canvas = el("bench-canvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  if (!benchmark || !benchmark.modified_zscore_mad) {
    ctx.fillStyle = "#57606a";
    ctx.font = "13px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx.fillText("Ground-truth labels unavailable for custom CSV benchmark.", 40, H / 2);
    return;
  }

  const z = benchmark.standard_zscore;
  const m = benchmark.modified_zscore_mad;
  const rows = [
    ["Precision", z.precision * 100, m.precision * 100],
    ["Recall", z.recall * 100, m.recall * 100],
    ["F1 Score", z.f1_score * 100, m.f1_score * 100],
  ];

  const pad = { l: 42, r: 20, t: 38, b: 36 };
  const ph = H - pad.t - pad.b;
  const gw = (W - pad.l - pad.r) / 3;

  ctx.font = "11.5px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  ctx.fillStyle = "#8b949e"; ctx.fillRect(pad.l, 12, 10, 10);
  ctx.fillStyle = "#1f2328"; ctx.fillText("Classical Z-Score", pad.l + 15, 21);
  ctx.fillStyle = "#1a7f37"; ctx.fillRect(pad.l + 135, 12, 10, 10);
  ctx.fillStyle = "#1f2328"; ctx.fillText("Modified Z-Score (MAD)", pad.l + 150, 21);

  rows.forEach(([label, zv, mv], idx) => {
    const gx = pad.l + idx * gw + 28;
    const bw = 42;
    const zh = (zv / 108) * ph;
    const mh = (mv / 108) * ph;

    ctx.fillStyle = "#8b949e";
    ctx.fillRect(gx, pad.t + ph - zh, bw, zh);
    ctx.fillStyle = "#1f2328";
    ctx.fillText(`${zv.toFixed(1)}%`, gx + 4, pad.t + ph - zh - 6);

    ctx.fillStyle = "#1a7f37";
    ctx.fillRect(gx + bw + 10, pad.t + ph - mh, bw, mh);
    ctx.fillStyle = "#1a7f37";
    ctx.fillText(`${mv.toFixed(1)}%`, gx + bw + 14, pad.t + ph - mh - 6);

    ctx.fillStyle = "#57606a";
    ctx.fillText(label, gx + 20, H - 12);
  });
}

async function refreshTable() {
  const tier = el("tier-filter").value;
  const niche = el("niche-filter").value;
  const search = el("search-input").value.trim().toLowerCase();

  let items;
  if (staticMode) {
    items = staticScoredProfiles
      .filter((r) => (tier === "all" || r.roi_tier === tier) && (niche === "all" || r.niche === niche) && (!search || r.creator_id.toLowerCase().includes(search) || r.niche.toLowerCase().includes(search)))
      .sort((a, b) => b.max_abs_mad_zscore - a.max_abs_mad_zscore)
      .slice(0, 60);
  } else {
    const qs = new URLSearchParams({
      tier, niche, search, limit: "60",
      mad_threshold: el("mad-slider").value,
      z_threshold: el("z-slider").value,
      cv_cutoff: el("cv-slider").value,
    });
    const res = await fetch(`/api/creators?${qs}`);
    items = (await res.json()).items;
  }

  const tbody = el("creator-tbody");
  tbody.innerHTML = "";
  items.forEach((r, idx) => {
    const tr = document.createElement("tr");
    const pillCls = r.roi_tier === "Consistent High-ROI" ? "pill-high" : r.roi_tier === "Flagged / High-Risk" ? "pill-risk" : "pill-mod";
    tr.innerHTML = `
      <td><strong>${r.creator_id}</strong></td>
      <td>${r.niche}</td>
      <td>${Number(r.followers).toLocaleString()}</td>
      <td>${(r.median_like_to_view * 100).toFixed(2)}%</td>
      <td>${(r.median_comment_to_view * 100).toFixed(2)}%</td>
      <td>${r.max_rolling_7_cv.toFixed(2)}</td>
      <td>${r.max_abs_mad_zscore.toFixed(2)}</td>
      <td><span class="pill ${pillCls}">${r.roi_tier}</span></td>
    `;
    tr.onclick = () => inspectCreator(r.creator_id, tr);
    tbody.appendChild(tr);
    if (idx === 0 && !document.querySelector("tbody tr.selected")) {
      inspectCreator(r.creator_id, tr);
    }
  });
}

async function inspectCreator(creatorId, rowEl = null) {
  document.querySelectorAll("tbody tr.selected").forEach((r) => r.classList.remove("selected"));
  if (rowEl) rowEl.classList.add("selected");

  let d;
  if (staticMode) {
    const posts = staticPostsByCreator.get(creatorId);
    if (!posts || !posts.length) return;
    d = { creator_id: creatorId, niche: posts[0].niche, followers: posts[0].followers, posts };
  } else {
    const res = await fetch(`/api/creators/${encodeURIComponent(creatorId)}`);
    if (!res.ok) return;
    d = await res.json();
  }

  el("detail-title").textContent = `${d.creator_id} · ${d.niche} (${d.followers.toLocaleString()} followers)`;
  const posts = d.posts;
  drawTimeline(posts);

  const maxViews = Math.max(...posts.map((p) => p.views));
  const avgLtv = posts.reduce((s, p) => s + p.like_to_view, 0) / posts.length;
  const maxCv = Math.max(...posts.map((p) => p.rolling_7_cv));
  el("detail-stats").innerHTML = `
    <strong>Peak Post Views:</strong> ${maxViews.toLocaleString()} &nbsp;|&nbsp;
    <strong>Avg Like/View:</strong> ${(avgLtv * 100).toFixed(2)}% &nbsp;|&nbsp;
    <strong>Peak 7-Post CV:</strong> ${maxCv.toFixed(2)}
  `;
}

function drawTimeline(posts) {
  const canvas = el("timeline-canvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (!posts.length) return;

  const pad = { l: 42, r: 42, t: 28, b: 28 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const maxV = Math.max(...posts.map((p) => p.views), 1);
  const maxLtv = Math.max(...posts.map((p) => p.like_to_view * 100), 10);

  const sx = (i) => pad.l + (i / Math.max(posts.length - 1, 1)) * pw;
  const syL = (l) => pad.t + ph - (l / maxLtv) * ph;

  const bw = Math.max(8, pw / posts.length - 6);
  posts.forEach((p, i) => {
    const x = sx(i) - bw / 2;
    const h = (p.views / maxV) * ph;
    ctx.fillStyle = "rgba(9, 105, 218, 0.25)";
    ctx.fillRect(x, pad.t + ph - h, bw, h);
  });

  ctx.strokeStyle = "#1a7f37";
  ctx.lineWidth = 2.1;
  ctx.beginPath();
  posts.forEach((p, i) => {
    const x = sx(i), y = syL(p.like_to_view * 100);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.font = "11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  ctx.fillStyle = "#0969da"; ctx.fillText("Bars: Views", pad.l, 16);
  ctx.fillStyle = "#1a7f37"; ctx.fillText("Line: Like-to-View %", pad.l + 90, 16);
  ctx.fillStyle = "#57606a"; ctx.fillText("Post #1 → #" + posts.length, W / 2 - 36, H - 8);
}

el("scatter-canvas").addEventListener("click", (ev) => {
  const rect = ev.target.getBoundingClientRect();
  const scaleX = ev.target.width / rect.width;
  const scaleY = ev.target.height / rect.height;
  const cx = (ev.clientX - rect.left) * scaleX;
  const cy = (ev.clientY - rect.top) * scaleY;

  let best = null, bestDist = 18 * 18;
  scatterScreenPts.forEach((p) => {
    const d2 = (p.px - cx) ** 2 + (p.py - cy) ** 2;
    if (d2 < bestDist) { bestDist = d2; best = p.id; }
  });
  if (best) inspectCreator(best);
});

["mad-slider", "z-slider", "cv-slider"].forEach((id) => {
  el(id).addEventListener("input", () => {
    clearTimeout(scoreTimer);
    scoreTimer = setTimeout(rescore, 75);
  });
});

["tier-filter", "niche-filter"].forEach((id) => el(id).addEventListener("change", refreshTable));
el("search-input").addEventListener("input", () => { clearTimeout(scoreTimer); scoreTimer = setTimeout(refreshTable, 120); });

el("csv-file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const csv_text = await file.text();
  let data;
  if (staticMode) {
    try {
      const rows = parseCSV(csv_text);
      if (!rows.length || !("creator_id" in rows[0]) || !("views" in rows[0])) {
        throw new Error("CSV must include creator_id, post_idx, views, likes, comments");
      }
      staticBaseProfiles = engineerPostsInBrowser(rows);
      data = scoreProfilesInBrowser(
        staticBaseProfiles,
        parseFloat(el("mad-slider").value),
        parseFloat(el("z-slider").value),
        parseFloat(el("cv-slider").value)
      );
    } catch (err) {
      alert(err.message || "CSV parse error");
      return;
    }
  } else {
    const res = await fetch("/api/upload-csv", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        csv_text,
        mad_threshold: parseFloat(el("mad-slider").value),
        z_threshold: parseFloat(el("z-slider").value),
        cv_cutoff: parseFloat(el("cv-slider").value),
      }),
    });
    if (!res.ok) {
      const err = await res.json();
      alert(err.detail || "CSV upload failed");
      return;
    }
    data = await res.json();
  }
  applyPayload(data);
  populateNiches(data.niches || []);
  await refreshTable();
});

el("reset-btn").addEventListener("click", loadOverview);

loadOverview();
