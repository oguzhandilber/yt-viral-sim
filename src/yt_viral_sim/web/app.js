const $ = (id) => document.getElementById(id);

let latestArenaResult = null;
let cachedVideos = [];

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `HTTP ${res.status}`);
  }
  return res.json();
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

async function loadHeaderAndNiches() {
  const [stats, niches, videosData] = await Promise.all([
    api("/api/stats"),
    api("/api/niches"),
    api("/api/videos?limit=50"),
  ]);

  const pills = $("header-pills");
  const m = stats.latest_model;
  pills.innerHTML = `
    <span class="pill ok">Video: ${stats.videos} | Çift: ${stats.counterfactual_pairs}</span>
    <span class="pill ${m ? "ok" : "warn"}">${
      m ? `Ranker Acc: %${(m.pairwise_accuracy * 100).toFixed(1)} · τ=${m.kendall_tau}` : "Model Eğitilmedi"
    }</span>
    <span class="pill">Studio Kalibrasyon: ${stats.studio_telemetry}</span>
  `;

  const nicheSelects = ["arena-niche", "ret-niche", "tourn-niche", "mine-niche"];
  const nicheOpts = Object.entries(niches)
    .map(([k, v]) => `<option value="${k}">${v.label} ($${v.expected_rpm_usd} RPM)</option>`)
    .join("");
  nicheSelects.forEach((id) => {
    $(id).innerHTML = nicheOpts;
  });
  if ($("arena-niche").querySelector('option[value="tech_ai"]')) {
    nicheSelects.forEach((id) => ($(id).value = "tech_ai"));
  }

  cachedVideos = videosData.videos || [];
  const sampleSel = $("arena-sample-vid");
  sampleSel.innerHTML =
    `<option value="">-- Görselsiz Simüle Et --</option>` +
    cachedVideos
      .filter((v) => v.thumbnail_local)
      .slice(0, 25)
      .map((v) => `<option value="${v.video_id}">[${v.niche}] ${v.title.slice(0, 52)} (${v.outlier_score}x)</option>`)
      .join("");

  // Default select first thumbnail if available
  const firstWithThumb = cachedVideos.find((v) => v.thumbnail_local);
  if (firstWithThumb) sampleSel.value = firstWithThumb.video_id;

  renderTrainingTab(stats);
}

function renderArenaResult(data) {
  latestArenaResult = data;
  const a = data.variant_a;
  const b = data.variant_b;

  const blinkText = a.blink_test.has_image
    ? `${a.blink_test.passed ? "GEÇTİ" : "KALDI"} (%${a.blink_test.convergence_pct})`
    : "Görsel Yok";

  const ctrLabel = a.format === "shorts" ? "Scroll-Stop Tahmini" : "Tahmini Browse CTR";
  const ctrVal = a.format === "shorts" ? `%${a.predicted_scroll_stop_pct}` : `%${a.predicted_browse_ctr_pct}`;

  $("arena-metrics").innerHTML = `
    <div class="metric-box"><div class="metric-label">Arena Win-Rate</div><div class="metric-val" style="color:var(--green)">%${a.win_rate_pct}</div><div class="metric-sub">11 rakibe karşı</div></div>
    <div class="metric-box"><div class="metric-label">${ctrLabel}</div><div class="metric-val" style="color:var(--accent-2)">${ctrVal}</div><div class="metric-sub">Foveal odak: %${a.foveal_capture_prob}</div></div>
    <div class="metric-box"><div class="metric-label">200ms Blink-Testi</div><div class="metric-val" style="color:${a.blink_test.passed ? "var(--green)" : "var(--amber)"}">${blinkText}</div><div class="metric-sub">Crowding: ${a.context_signals.crowding_index}</div></div>
    <div class="metric-box"><div class="metric-label">Pişmanlık (Regret) Riski</div><div class="metric-val" style="color:${a.regret_risk_pct > 45 ? "var(--red)" : "var(--green)"}">%${a.regret_risk_pct}</div><div class="metric-sub">Novelty: ${a.context_signals.visual_novelty}</div></div>
  `;

  if (b) {
    const diff = (a.win_rate_pct - b.win_rate_pct).toFixed(1);
    const winner = a.win_rate_pct >= b.win_rate_pct ? "A Varyantı" : "B Varyantı";
    $("arena-ab-banner").innerHTML = `<div class="alert-item" style="border-left-color:var(--accent-2)"><strong>A/B Karşılaştırma:</strong> ${winner} önde (A: %${a.win_rate_pct} vs B: %${b.win_rate_pct}, fark ${diff > 0 ? "+" : ""}${diff} puan).</div>`;
  } else {
    $("arena-ab-banner").innerHTML = "";
  }

  const ocrInfo = a.ocr || {};
  const extDem = a.external_demand || {};
  const ytSug = (extDem.yt_autocomplete || {}).suggestions || [];

  $("arena-alerts").innerHTML =
    `<div class="alert-item" style="border-left-color:var(--${a.confidence?.color || "amber"})">
       <strong>Tahmin Güven Katmanı:</strong> <span class="tag ${a.confidence?.tier === "HIGH_CONFIDENCE" ? "SCALE" : "PROBE"}">${a.confidence?.label_tr || "Orta Güven"}</span>
       ${a.attribution ? ` · Katkılar → Görsel: <b>${a.attribution.visual_packaging}</b> | Başlık/TAM: <b>${a.attribution.title_tam}</b> | Süre Uyumu: <b>${a.attribution.duration_fit}</b> | Yenilik: <b>${a.attribution.novelty_crowding}</b>` : ""}
     </div>
     <div class="alert-item" style="border-left-color:var(--purple)">
       <strong>Thumbnail OCR &amp; Dış Talep:</strong>
       Okunan Metin: <code>${ocrInfo.ocr_text || "(yok)"}</code> (${ocrInfo.ocr_word_count || 0} kelime · Bilgi Kazancı: <b>${ocrInfo.ocr_title_info_gain ?? 0}</b>) ·
       Wiki TAM: <b>${extDem.wiki_entity || "-"}</b> (log=${extDem.ext_wiki_log_tam ?? 0}) ·
       YT Autocomplete: <b>${ytSug.slice(0, 3).join(", ") || "-"}</b>
     </div>` +
    a.alerts.map((al) => `<div class="alert-item">${al}</div>`).join("");

  $("arena-personas").innerHTML = `
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;">
      ${a.persona_breakdown
        .map(
          (p) => `<div class="metric-box">
            <div class="metric-label">${p.label_tr} (%${Math.round(p.weight * 100)})</div>
            <div style="font-size:16px;font-weight:700;margin-top:3px;">Win %${p.win_rate_pct}</div>
            <div class="metric-sub">Grid Payı: %${p.grid_click_share}</div>
          </div>`
        )
        .join("")}
    </div>`;

  renderArenaGrid();
}

function renderArenaGrid() {
  if (!latestArenaResult) return;
  const a = latestArenaResult.variant_a;
  const showHeat = $("toggle-heatmap").checked;
  const sampleVid = $("arena-sample-vid").value;
  const candThumb =
    showHeat && a.blink_test.heatmap_data_uri
      ? a.blink_test.heatmap_data_uri
      : sampleVid
      ? `/thumbnails/${sampleVid}.jpg`
      : "";

  const candCard = `
    <div class="yt-card candidate">
      <div class="yt-thumb-wrap">
        ${candThumb ? `<img src="${candThumb}" alt="Candidate" />` : `<div style="display:grid;place-items:center;height:100%;color:var(--muted);font-size:12px;">Görsel Yok</div>`}
        <span class="yt-badge cand">SENİN ADAYIN · Win %${a.win_rate_pct}</span>
      </div>
      <div class="yt-card-body">
        <div class="yt-card-title">${a.title}</div>
        <div class="yt-card-meta"><span>CTR ~%${a.predicted_browse_ctr_pct}</span><span>Saccade #${a.saccade_rank}</span></div>
      </div>
    </div>
  `;

  const compCards = a.competitor_grid
    .map(
      (c) => `
    <div class="yt-card">
      <div class="yt-thumb-wrap">
        ${c.thumbnail_local || c.thumbnail_url ? `<img src="${c.thumbnail_local || c.thumbnail_url}" alt="Competitor" />` : ""}
        <span class="yt-badge">${c.outlier_score}x Outlier</span>
      </div>
      <div class="yt-card-body">
        <div class="yt-card-title">${c.title}</div>
        <div class="yt-card-meta"><span>${(c.view_count / 1000).toFixed(0)}k izlenme</span><span>Util ${c.utility}</span></div>
      </div>
    </div>`
    )
    .join("");

  $("arena-grid").innerHTML = candCard + compCards;
}

async function runArena() {
  const btn = $("btn-run-arena");
  btn.disabled = true;
  try {
    const fd = new FormData();
    fd.append("title", $("arena-title-a").value);
    fd.append("title_b", $("arena-title-b").value);
    fd.append("niche", $("arena-niche").value);
    fd.append("format", $("arena-format").value);
    fd.append("sample_video_id", $("arena-sample-vid").value);
    const file = $("arena-thumb-file").files[0];
    if (file) fd.append("thumbnail", file);
    const res = await api("/api/arena/simulate", { method: "POST", body: fd });
    renderArenaResult(res);
  } catch (e) {
    alert("Simülasyon hatası: " + e.message);
  } finally {
    btn.disabled = false;
  }
}

function renderRetentionChart(ret) {
  const w = 780, h = 230, pad = 34;
  const curves = ret.persona_curves;
  const avg = ret.avg_curve;
  const n = avg.length || 1;
  const colors = {
    niche_expert: "#38bdf8",
    late_night_scroller: "#f59e0b",
    skeptical_nonsub: "#ef4444",
    binge_watcher: "#22c55e",
  };
  const toPath = (arr) =>
    arr
      .map((val, idx) => {
        const x = pad + (idx / Math.max(n - 1, 1)) * (w - 2 * pad);
        const y = h - pad - (val / 100) * (h - 2 * pad);
        return `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  const spikes = ret.exit_interviews
    .map((ei) => {
      const idx = Math.min(ei.t_exit_s, n - 1);
      const x = pad + (idx / Math.max(n - 1, 1)) * (w - 2 * pad);
      const val = avg[idx] || 50;
      const y = h - pad - (val / 100) * (h - 2 * pad);
      return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="5" fill="#ff3b5c" stroke="#fff" stroke-width="1.5" />
              <text x="${x.toFixed(1)}" y="${(y - 9).toFixed(1)}" fill="#ff3b5c" font-size="10" text-anchor="middle">${ei.t_exit_s}s</text>`;
    })
    .join("");

  $("ret-chart-wrap").innerHTML = `
    <svg class="chart" viewBox="0 0 ${w} ${h}">
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="#2b364d" />
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#2b364d" />
      <text x="6" y="${pad + 4}" fill="#8b98b0" font-size="10">100%</text>
      <text x="10" y="${h / 2}" fill="#8b98b0" font-size="10">50%</text>
      <text x="${w / 2}" y="${h - 8}" fill="#8b98b0" font-size="10" text-anchor="middle">Süre (0 - ${n}sn)</text>
      ${Object.entries(curves)
        .map(([pid, arr]) => `<path d="${toPath(arr)}" fill="none" stroke="${colors[pid] || "#94a3b8"}" stroke-width="1.6" opacity="0.75" />`)
        .join("")}
      <path d="${toPath(avg)}" fill="none" stroke="#ffffff" stroke-width="2.6" />
      ${spikes}
    </svg>
    <div style="display:flex;gap:14px;flex-wrap:wrap;margin-top:8px;font-size:11.5px;color:var(--muted);">
      <span style="color:#fff;">━ Ortalama S(t)</span>
      <span style="color:#38bdf8;">━ Niş Uzmanı</span>
      <span style="color:#f59e0b;">━ Gece Kaydırıcısı</span>
      <span style="color:#ef4444;">━ Şüpheci Yeni</span>
      <span style="color:#22c55e;">━ Binge Watcher</span>
    </div>
  `;
}

async function runRetention() {
  const btn = $("btn-run-ret");
  btn.disabled = true;
  try {
    const res = await api("/api/retention/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: $("ret-title").value,
        script: $("ret-script").value,
        niche: $("ret-niche").value,
        format: $("ret-format").value,
      }),
    });
    const r = res.retention;
    const d = res.comment_debate;

    const hmPred = r.crowd_heatmap_prediction;
    $("ret-metrics").innerHTML = `
      <div class="metric-box"><div class="metric-label">30sn Retention</div><div class="metric-val" style="color:var(--green)">%${r.retention_30s_pct}</div><div class="metric-sub">3sn ScrollStop: %${r.retention_30s_pct ? r.retention_3s_pct : 0}</div></div>
      <div class="metric-box"><div class="metric-label">Ort. İzlenme</div><div class="metric-val" style="color:var(--accent-2)">%${r.avg_percentage_viewed}</div><div class="metric-sub">${r.estimated_avd_s}sn / ${r.duration_s}sn</div></div>
      <div class="metric-box"><div class="metric-label">Vaat-Ödül Eşleşmesi</div><div class="metric-val">${(r.promise_match_0_30 * 100).toFixed(0)}%</div><div class="metric-sub">Hikâye Açılışı: ${r.story_cold_open_detected ? "EVET" : "HAYIR"} · Dead-Zone: ${r.dead_zone_seconds}sn</div></div>
      <div class="metric-box"><div class="metric-label">Crowd-Heatmap Tahmini</div><div class="metric-val" style="color:var(--purple)">${hmPred ? "%" + hmPred.predicted_crowd_sustained_pct : d.predicted_comments_per_1k + "/1k"}</div><div class="metric-sub">${hmPred ? `Erken: %${hmPred.predicted_crowd_early_pct} · Yorum: ${d.predicted_comments_per_1k}/1k` : d.velocity_tier}</div></div>
    `;

    renderRetentionChart(r);

    $("ret-interviews").innerHTML = r.exit_interviews
      .map(
        (ei) => `<div class="interview-card">
          <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:4px;">
            <strong>@${ei.t_exit_s}sn · ${ei.persona_label}</strong>
            <span class="tag">${ei.trigger_code}</span>
          </div>
          <div style="font-size:12.5px;">"${ei.quote}"</div>
        </div>`
      )
      .join("");

    const shortsBox =
      r.format === "shorts"
        ? `<div class="alert-item" style="border-left-color:var(--purple)"><strong>Shorts Fiziği:</strong> Viewed %${r.shorts_physics.viewed_vs_swiped_pct} · Loop Dikişi: %${r.shorts_physics.predicted_loop_rate_pct}</div>`
        : "";

    $("ret-audit").innerHTML = `
      <div class="alert-item" style="border-left-color:${r.epistemic_audit.passed ? "var(--green)" : "var(--red)"}">
        <strong>Epistemik Değer Denetimi:</strong> ${r.epistemic_audit.verdict_tr}
      </div>
      ${shortsBox}
      <div class="alert-item" style="border-left-color:var(--accent-2)">
        <strong>Yorum Kutuplaşması:</strong> ${d.verdict_tr}
      </div>
    `;
  } finally {
    btn.disabled = false;
  }
}

async function runTournament() {
  const btn = $("btn-run-tourn");
  btn.disabled = true;
  try {
    const res = await api("/api/tournament/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        topic: $("tourn-topic").value,
        niche: $("tourn-niche").value,
        language: $("tourn-lang").value,
      }),
    });
    $("tourn-results").innerHTML = `
      <div class="alert-item" style="border-left-color:var(--green)">
        <strong>Turnuva Kazananı (${res.winner.archetype}):</strong> ${res.winner.title} · <strong>Kritik Skor: ${res.winner.critic_score}</strong>
      </div>
      <table>
        <thead>
          <tr><th>Arketip</th><th>Başlık</th><th>Kritik Skor</th><th>Win %</th><th>Ret30 %</th><th>Regret %</th><th>Eleştirmen Notu</th></tr>
        </thead>
        <tbody>
          ${res.candidates
            .map(
              (c, idx) => `<tr>
                <td><span class="tag ${idx === 0 ? "SCALE" : c.penalties.length ? "KILL" : ""}">${c.archetype}</span></td>
                <td><strong>${c.title}</strong></td>
                <td><strong>${c.critic_score}</strong></td>
                <td>%${c.arena_win_rate_pct}</td>
                <td>%${c.retention_30s_pct}</td>
                <td style="color:${c.regret_risk_pct > 45 ? "var(--red)" : "var(--green)"}">%${c.regret_risk_pct}</td>
                <td>${c.penalties.length ? c.penalties.join(", ") : "Geçti (Epistemik + Dengeli)"}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;
  } finally {
    btn.disabled = false;
  }
}

async function renderTrainingTab(stats = null) {
  if (!stats) stats = await api("/api/stats");
  const modelData = await api("/api/model/latest");
  const m = modelData.model_run;
  const traps = modelData.false_positive_traps || [];

  $("train-metrics").innerHTML = m
    ? `
    <div class="metric-box"><div class="metric-label">Pairwise Accuracy</div><div class="metric-val" style="color:var(--green)">%${(m.pairwise_accuracy * 100).toFixed(1)}</div><div class="metric-sub">${m.train_pairs} eğitim / ${m.val_pairs} test çifti</div></div>
    <div class="metric-box"><div class="metric-label">Kendall-τ Sıralama</div><div class="metric-val" style="color:var(--accent-2)">${m.kendall_tau}</div><div class="metric-sub">Out-of-time doğrulama</div></div>
    <div class="metric-box"><div class="metric-label">Brier Score</div><div class="metric-val">${m.brier_score}</div><div class="metric-sub">ECE Kalibrasyon: ${m.ece}</div></div>
    <div class="metric-box"><div class="metric-label">Veri Havuzu</div><div class="metric-val">${stats.videos} Video</div><div class="metric-sub">${stats.counterfactual_pairs} counterfactual çift</div></div>
  `
    : `<div class="metric-box"><div class="metric-label">Durum</div><div class="metric-val">Henüz Eğitilmedi</div></div>`;

  if (m && m.feature_importance) {
    const entries = Object.entries(m.feature_importance).slice(0, 10);
    const maxV = Math.max(...entries.map((e) => e[1]), 0.01);
    $("feature-imp-bars").innerHTML = entries
      .map(
        ([k, v]) => `<div style="margin-bottom:8px;">
          <div style="display:flex;justify-content:space-between;font-size:12px;"><span>${k}</span><span>${(v * 100).toFixed(1)}%</span></div>
          <div class="bar-bg"><div class="bar-fill" style="width:${(v / maxV) * 100}%"></div></div>
        </div>`
      )
      .join("");
  }

  $("traps-list").innerHTML = traps.length
    ? traps
        .map(
          (t) => `<div class="alert-item" style="border-left-color:var(--red)">
            <strong>[${t.niche}]</strong> ${t.failure_reason}
          </div>`
        )
        .join("")
    : `<p style="color:var(--muted);font-size:13px;">Henüz kritik false-positive tuzağı kaydedilmedi.</p>`;
}

async function renderPortfolioTab() {
  const data = await api("/api/portfolio");
  const { bandit, pareto, policy, dna_transfer } = data;
  const pMap = Object.fromEntries(pareto.map((p) => [p.channel_key, p]));

  $("port-metrics").innerHTML = `
    <div class="metric-box"><div class="metric-label">MAB Hedef Dağılım</div><div class="metric-val">%${bandit.target_split.exploit_pct} / %${bandit.target_split.mutate_pct} / %${bandit.target_split.explore_pct}</div><div class="metric-sub">Exploit / Mutate / Explore</div></div>
    <div class="metric-box"><div class="metric-label">CUSUM Kayma Dedektörü</div><div class="metric-val" style="color:${bandit.cusum_drift.drift_detected ? "var(--amber)" : "var(--green)"}">${bandit.cusum_drift.drift_detected ? "KAYMA VAR" : "STABİL"}</div><div class="metric-sub">Skor: ${bandit.cusum_drift.cusum_score}</div></div>
    <div class="metric-box"><div class="metric-label">Politika Riski</div><div class="metric-val" style="color:${policy.risk_level === "LOW" ? "var(--green)" : "var(--amber)"}">${policy.risk_level}</div><div class="metric-sub">Blast-Radius Denetimi</div></div>
    <div class="metric-box"><div class="metric-label">Aktif Kanal</div><div class="metric-val">${bandit.channels.length}</div><div class="metric-sub">Radar + Varlık Portföyü</div></div>
  `;

  $("port-table-wrap").innerHTML = `
    <table>
      <thead>
        <tr><th>Kanal</th><th>Rol / Format</th><th>Kill-Gate</th><th>MAB Kapasite</th><th>eRPM</th><th>Net / Video</th><th>Pareto</th></tr>
      </thead>
      <tbody>
        ${bandit.channels
          .map((ch) => {
            const p = pMap[ch.channel_key] || {};
            return `<tr>
              <td><strong>${ch.name}</strong><br><small style="color:var(--muted)">${ch.niche} · ${ch.adsense_cluster}</small></td>
              <td>${ch.role} / ${ch.format}</td>
              <td><span class="tag ${ch.gate_decision}">${ch.gate_decision}</span><br><small style="color:var(--muted)">${ch.gate_reason}</small></td>
              <td><strong>%${ch.recommended_capacity_pct}</strong><div class="bar-bg" style="margin-top:4px;"><div class="bar-fill" style="width:${Math.min(100, ch.recommended_capacity_pct * 2)}%"></div></div></td>
              <td>$${p.total_erpm_usd ?? 0}</td>
              <td style="color:${(p.net_value_per_video_usd || 0) >= 0 ? "var(--green)" : "var(--red)"}">$${p.net_value_per_video_usd ?? 0}</td>
              <td>${p.is_pareto ? "★ Pareto" : "-"}</td>
            </tr>`;
          })
          .join("")}
      </tbody>
    </table>
  `;

  // Pareto SVG Scatter
  const w = 520, h = 240, pad = 38;
  const maxViews = Math.max(...pareto.map((p) => p.est_views_per_video), 10000);
  const maxErpm = Math.max(...pareto.map((p) => p.total_erpm_usd), 10);
  $("pareto-chart-wrap").innerHTML = `
    <svg class="chart" viewBox="0 0 ${w} ${h}">
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="#2b364d" />
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#2b364d" />
      <text x="${w / 2}" y="${h - 8}" fill="#8b98b0" font-size="10" text-anchor="middle">Tahmini İzlenme / Video</text>
      <text x="12" y="${pad - 8}" fill="#8b98b0" font-size="10">eRPM ($)</text>
      ${pareto
        .map((p) => {
          const x = pad + (p.est_views_per_video / maxViews) * (w - 2 * pad);
          const y = h - pad - (p.total_erpm_usd / maxErpm) * (h - 2 * pad);
          const col = p.is_pareto ? "#22c55e" : "#38bdf8";
          return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${p.is_pareto ? 7 : 5}" fill="${col}" />
                  <text x="${x.toFixed(1)}" y="${(y - 9).toFixed(1)}" fill="#cbd5e1" font-size="9.5" text-anchor="middle">${p.name.slice(0, 14)}</text>`;
        })
        .join("")}
    </svg>
  `;

  $("policy-wrap").innerHTML =
    policy.warnings
      .map((w) => `<div class="alert-item" style="border-left-color:${w.severity === "OK" ? "var(--green)" : "var(--amber)"}"><strong>[${w.severity}]</strong> ${w.message}</div>`)
      .join("") +
    `<ul style="font-size:12px;color:var(--muted);padding-left:18px;">${policy.compliance_checklist.map((c) => `<li>${c}</li>`).join("")}</ul>`;

  $("dna-wrap").innerHTML = dna_transfer
    .map(
      (d) => `<div class="interview-card">
        <div style="font-size:12px;"><strong>${d.source_title}</strong> (${d.outlier_score}x)</div>
        <div style="font-size:11.5px;color:var(--accent-2);margin-top:3px;">DNA: ${d.extracted_dna.join(" · ")}</div>
        <div style="font-size:11.5px;color:var(--muted);margin-top:2px;">${d.transfer_template}</div>
      </div>`
    )
    .join("");
}

window.addEventListener("DOMContentLoaded", async () => {
  setupTabs();
  await loadHeaderAndNiches();

  $("btn-run-arena").addEventListener("click", runArena);
  $("btn-vlm-judge").addEventListener("click", async () => {
    const btn = $("btn-vlm-judge");
    btn.disabled = true;
    try {
      const fd = new FormData();
      fd.append("title_a", $("arena-title-a").value);
      fd.append("title_b", $("arena-title-b").value || "Generic Overview Guide");
      fd.append("niche", $("arena-niche").value);
      fd.append("sample_video_id", $("arena-sample-vid").value);
      const file = $("arena-thumb-file").files[0];
      if (file) fd.append("thumbnail_a", file);
      const res = await api("/api/vlm/judge", { method: "POST", body: fd });
      $("arena-ab-banner").innerHTML = `<div class="alert-item" style="border-left-color:var(--green)">
        <strong>Hakem (${res.judge_backend}):</strong> Kazanan <b>${res.winner}</b> (P(A&gt;B)=%${(res.prob_a_wins * 100).toFixed(1)} · Pozisyon Tutarlı: ${res.position_consistent ? "EVET" : "HAYIR"}) — ${res.reasoning_tr}
      </div>`;
    } finally {
      btn.disabled = false;
    }
  });
  $("toggle-heatmap").addEventListener("change", renderArenaGrid);
  $("btn-run-ret").addEventListener("click", runRetention);
  $("btn-run-tourn").addEventListener("click", runTournament);

  $("btn-retrain").addEventListener("click", async () => {
    $("train-status").textContent = "Eğitiliyor (Out-of-Time Backtest)...";
    const m = await api("/api/train", { method: "POST" });
    $("train-status").textContent = `Tamamlandı! Accuracy: %${(m.pairwise_accuracy * 100).toFixed(1)}, Kendall-τ: ${m.kendall_tau}, Brier: ${m.brier_score}`;
    await loadHeaderAndNiches();
  });

  $("btn-cal-sample").addEventListener("click", async () => {
    $("train-status").textContent = "Sim-to-Real Studio kalibrasyonu çalışıyor...";
    const res = await api("/api/calibrate/sample", { method: "POST" });
    $("train-status").textContent = `Kalibre edildi! Persona Shift: ${res.persona_calibration.theta_shift}, CTR MAE: ${res.persona_calibration.calibrated_ctr_mae}`;
    await loadHeaderAndNiches();
  });

  $("btn-run-bench").addEventListener("click", async () => {
    const btn = $("btn-run-bench");
    btn.disabled = true;
    btn.textContent = "Koşuluyor...";
    try {
      const res = await api("/api/benchmark/run?fetch_transcripts=false&pairs=12", { method: "POST" });
      renderBenchmarkTab(res.benchmark);
    } finally {
      btn.disabled = false;
      btn.textContent = "Benchmark Yeniden Koştur";
    }
  });

  $("btn-run-exp").addEventListener("click", async () => {
    const btn = $("btn-run-exp");
    btn.disabled = true;
    btn.textContent = "Deneyler Koşuluyor...";
    try {
      const res = await api("/api/experiments/run", { method: "POST" });
      renderExperimentsSection(res.experiments);
    } finally {
      btn.disabled = false;
      btn.textContent = "Deney Suite'ini Koştur";
    }
  });

  $("btn-mine").addEventListener("click", async () => {
    $("mine-status").textContent = "yt-dlp ile kanal kazınıyor (15-30sn sürebilir)...";
    try {
      const res = await api("/api/mine", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          handle_or_url: $("mine-handle").value,
          niche: $("mine-niche").value,
          max_videos: Number($("mine-max").value || 10),
        }),
      });
      $("mine-status").textContent = `Kazındı: ${JSON.stringify(res.mined)} | Toplam Çift: ${res.total_pairs}`;
      await loadHeaderAndNiches();
    } catch (e) {
      $("mine-status").textContent = "Hata: " + e.message;
    }
  });

  // Auto-run initial views so studio is immediately alive on load
  runArena();
  runRetention();
  renderPortfolioTab();
  loadBenchmarkTab();
  loadExperimentsSection();
});

async function loadExperimentsSection() {
  try {
    const data = await api("/api/experiments");
    if (data.experiments) renderExperimentsSection(data.experiments);
  } catch (e) {}
}

function renderExperimentsSection(rep) {
  if (!rep) return;
  const p = rep.permutation_test || {};
  const lf = rep.locked_final_exam || {};
  const ret = rep.retention_vtt_ablation || {};
  const hm = rep.heatmap_retention_cv || {};
  $("exp-summary-wrap").innerHTML = `
    <div class="metrics-row">
      <div class="metric-box"><div class="metric-label">Permütasyon p-value</div><div class="metric-val" style="color:var(--green)">${p.p_value ?? "--"}</div><div class="metric-sub">${p.n_permutations || 0} rastgele permütasyon</div></div>
      <div class="metric-box"><div class="metric-label">5 Kilitli Kanal (Zero-Shot)</div><div class="metric-val" style="color:var(--accent-2)">${lf.micro_accuracy != null ? "%" + (lf.micro_accuracy * 100).toFixed(1) : "--"}</div><div class="metric-sub">${lf.n_pairs || 0} görülmemiş çift · AUC ${lf.auc_roc ?? "--"}</div></div>
      <div class="metric-box"><div class="metric-label">Kilitli Yüksek Güven</div><div class="metric-val" style="color:var(--green)">${lf.high_conf_acc != null ? "%" + (lf.high_conf_acc * 100).toFixed(1) : "--"}</div><div class="metric-sub">Kapsam: ${lf.high_conf_coverage != null ? "%" + (lf.high_conf_coverage * 100).toFixed(0) : "--"} · Vaka: ${lf.case_studies_accuracy != null ? "%" + (lf.case_studies_accuracy * 100).toFixed(1) : "--"}</div></div>
      <div class="metric-box"><div class="metric-label">Crowd-Heatmap LCO CV</div><div class="metric-val" style="color:var(--purple)">${hm.lco_pearson_r != null ? "r=" + hm.lco_pearson_r : (ret.new_story_semantic_win_rate != null ? "%" + (ret.new_story_semantic_win_rate * 100).toFixed(1) : "--")}</div><div class="metric-sub">${hm.n_heatmap_videos ? `${hm.n_heatmap_videos} video · MAE ${hm.lco_sustained_mae} · PW %${((hm.within_channel_pairwise_acc||0)*100).toFixed(0)}` : "Heatmap verisi"}</div></div>
    </div>`;

  $("exp-table-wrap").innerHTML = `
    <table>
      <thead><tr><th>Deney</th><th>Model / Özellik Seti</th><th>LCO Micro Acc</th><th>AUC</th><th>Brier</th><th>Yüksek Güven Acc</th></tr></thead>
      <tbody>
        ${(rep.ablations || [])
          .map(
            (e) => `<tr>
              <td><strong>${e.id}</strong></td>
              <td>${e.name}</td>
              <td><strong>%${(e.micro_accuracy * 100).toFixed(1)}</strong></td>
              <td>${e.auc_roc.toFixed(3)}</td>
              <td>${e.brier_score.toFixed(3)}</td>
              <td><span class="tag SCALE">%${(e.high_conf_acc * 100).toFixed(1)} (%${(e.high_conf_coverage * 100).toFixed(0)} kap.)</span></td>
            </tr>`
          )
          .join("")}
      </tbody>
    </table>`;

  if (lf.per_channel) {
    $("exp-locked-wrap").innerHTML = `
      <h4 style="margin:0 0 8px;font-size:13px;">Kilitli 5 Kanal Bazında Zero-Shot Sınav Sonuçları</h4>
      <table>
        <thead><tr><th>Kilitli Kanal</th><th>Niş</th><th>Çift</th><th>Zero-Shot Acc</th></tr></thead>
        <tbody>${lf.per_channel
          .map(
            (c) => `<tr><td><strong>${c.channel_name}</strong></td><td>${c.niche}</td><td>${c.n_pairs}</td><td><strong>%${(c.zero_shot_accuracy * 100).toFixed(1)}</strong></td></tr>`
          )
          .join("")}</tbody>
      </table>`;
  }
}

async function loadBenchmarkTab() {
  try {
    const data = await api("/api/benchmark");
    if (data.benchmark) renderBenchmarkTab(data.benchmark);
  } catch (e) {
    // ignore if none cached yet
  }
}

function renderBenchmarkTab(rep) {
  if (!rep) return;
  const t1 = rep.tier1_temporal_out_of_time;
  const t2 = rep.tier2_leave_channel_out;
  const t3 = rep.tier3_real_case_studies;

  $("bench-metrics").innerHTML = `
    <div class="metric-box"><div class="metric-label">Sızıntısız Temporal Acc</div><div class="metric-val" style="color:var(--green)">%${(t1.pairwise_accuracy * 100).toFixed(1)}</div><div class="metric-sub">${t1.n_train_videos} eğ. / ${t1.n_val_videos} test video · τ=${t1.kendall_tau}</div></div>
    <div class="metric-box"><div class="metric-label">Zero-Shot Kanal (Micro)</div><div class="metric-val" style="color:var(--accent-2)">%${(t2.micro_zero_shot_accuracy * 100).toFixed(1)}</div><div class="metric-sub">${t2.n_unseen_channels_tested} görülmemiş kanal (${t2.total_unseen_pairs} çift)</div></div>
    <div class="metric-box"><div class="metric-label">Viral vs Flop Arena</div><div class="metric-val" style="color:var(--green)">%${(t3.arena_head_to_head_accuracy * 100).toFixed(1)}</div><div class="metric-sub">${t3.arena_hits}/${t3.n_case_studies} vaka doğru</div></div>
    <div class="metric-box"><div class="metric-label">Transkript Ret30 Kazanan</div><div class="metric-val" style="color:var(--purple)">${t3.transcript_retention_win_rate != null ? "%" + (t3.transcript_retention_win_rate * 100).toFixed(1) : "N/A"}</div><div class="metric-sub">${t3.transcripts_compared} vaka karşılaştırıldı</div></div>
  `;

  $("bench-channels-wrap").innerHTML = `
    <table>
      <thead><tr><th>Kanal</th><th>Niş</th><th>Test Çifti</th><th>Zero-Shot Acc</th><th>Kendall-τ</th><th>Brier</th></tr></thead>
      <tbody>
        ${t2.per_channel
          .map(
            (c) => `<tr>
              <td><strong>${c.channel_name}</strong></td>
              <td>${c.niche}</td>
              <td>${c.n_pairs}</td>
              <td><strong style="color:${c.zero_shot_accuracy >= 0.65 ? "var(--green)" : "var(--amber)"}">%${(c.zero_shot_accuracy * 100).toFixed(1)}</strong></td>
              <td>${c.kendall_tau}</td>
              <td>${c.brier_score}</td>
            </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  $("bench-cases-wrap").innerHTML = `
    <table>
      <thead><tr><th>Kanal</th><th>Gerçek Viral (Outlier)</th><th>Gerçek Flop (Outlier)</th><th>P(V&gt;F)</th><th>Ret30 (V / F)</th><th>Sonuç</th></tr></thead>
      <tbody>
        ${t3.cases
          .map(
            (cs) => `<tr>
              <td><strong>${cs.channel_name}</strong><br><small style="color:var(--muted)">${cs.niche}</small></td>
              <td>${cs.viral.title}<br><small style="color:var(--green)">${(cs.viral.views / 1e6).toFixed(2)}M · ${cs.viral.outlier_score}x · Win %${cs.viral.arena_win_rate_pct}</small></td>
              <td>${cs.flop.title}<br><small style="color:var(--muted)">${(cs.flop.views / 1e6).toFixed(2)}M · ${cs.flop.outlier_score}x · Win %${cs.flop.arena_win_rate_pct}</small></td>
              <td><strong>%${(cs.pairwise_win_prob * 100).toFixed(1)}</strong></td>
              <td>${cs.viral.retention_30s_pct != null ? `%${cs.viral.retention_30s_pct} / %${cs.flop.retention_30s_pct}` : "-"}</td>
              <td><span class="tag ${cs.arena_correct ? "SCALE" : "KILL"}">${cs.arena_correct ? "DOĞRU" : "YANILDI"}</span></td>
            </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}
