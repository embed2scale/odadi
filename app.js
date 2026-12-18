/* ODADi — Interactive Real-Imagery Observatory */
(() => {
  "use strict";

  /* ==================== THEME TOGGLE ==================== */
  const body = document.body;
  const saved = localStorage.getItem("odadi-v2-theme");
  if (saved === "light") {
    body.classList.remove("theme-dark");
    body.classList.add("theme-light");
  }
  document.getElementById("theme-switch")?.addEventListener("click", () => {
    const isDark = body.classList.toggle("theme-dark");
    body.classList.toggle("theme-light", !isDark);
    localStorage.setItem("odadi-v2-theme", isDark ? "dark" : "light");
    redrawAllCharts();
  });

  /* ==================== NAV ACTIVE + SCROLL REVEAL ==================== */
  const menu = document.querySelector(".menu-toggle");
  const closeMenu = () => menu.setAttribute("aria-expanded", "false");
  menu.addEventListener("click", () => {
    menu.setAttribute("aria-expanded", menu.getAttribute("aria-expanded") !== "true");
  });
  document.addEventListener("click", (e) => {
    if (!menu.contains(e.target)) closeMenu();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
      closeMenu();
      menu.focus();
    }
  });
  const navLinks = [...document.querySelectorAll(".nav-pill a")];
  const secs = [...document.querySelectorAll("section[id]")];
  window.addEventListener(
    "scroll",
    () => {
      const y = window.scrollY + window.innerHeight * 0.35;
      let cur = "";
      for (const s of secs) if (s.offsetTop <= y) cur = s.id;
      navLinks.forEach((a) => a.classList.toggle("on", a.getAttribute("href") === `#${cur}`));
    },
    { passive: true },
  );

  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        for (const img of e.target.querySelectorAll("img[data-src]")) img.src = img.dataset.src;
        e.target.classList.add("in");
        io.unobserve(e.target);
      }
    },
    { rootMargin: "240px 0px" },
  );
  document.querySelectorAll(".reveal").forEach((el) => io.observe(el));

  // Animate hero KPIs on load
  document.querySelectorAll('.kpi-val[data-count]').forEach((el) => {
    const target = parseFloat(el.dataset.count);
    const dec = parseInt(el.dataset.dec || '0', 10);
    const suffix = el.dataset.suffix || '';
    const t0 = performance.now();
    const step = (now) => {
      const t = Math.min(1, (now - t0) / 900);
      const v = target * (1 - Math.pow(1 - t, 3));
      el.textContent = (dec ? v.toFixed(dec) : Math.round(v)) + suffix;
      if (t < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });

  /* ==================== REAL DISTURBANCE CASES (FROM FIGURE 4 & TABLE A7) ==================== */
  const CASES = [
    {
      id: "wildfire",
      name: "Wildfire",
      color: "var(--c-wildfire)",
      lag: "5 d",
      f1: "88.7%",
      desc: "Abrupt canopy combustion in Southern Spain & Sweden. Wildfire has the highest one-year class F1 for OlmoEarth S2.",
    },
    {
      id: "clearcut",
      name: "Clear cut",
      color: "var(--c-clearcut)",
      lag: "2 d",
      f1: "72.7%",
      desc: "Whole-stand timber harvest across Scandinavia. OlmoEarth S2 attributes clear cuts in a median of 2 days with crisp 10 m stand boundaries.",
    },
    {
      id: "thinning",
      name: "Thinning",
      color: "var(--c-thinning)",
      lag: "44.5 d",
      f1: "40.8%",
      desc: "Partial canopy removal leaving residual trees intact. FORDEAD largely misses this stand; our S2 model delineates and names the thinned patch.",
    },
    {
      id: "salvage",
      name: "Salvage",
      color: "var(--c-salvage)",
      lag: "20 d",
      f1: "59.2%",
      desc: "Sanitation logging following windthrow or bark beetle outbreaks in Germany & Czechia. Correctly separated from regular clear cuts.",
    },
    {
      id: "wind",
      name: "Wind",
      color: "var(--c-wind)",
      lag: "12 d",
      f1: "66.8%",
      desc: "Storm windthrow across 12 mapped European storms. Our S2 model catches the damaged corridor where FORDEAD and DIST-S1 stay silent.",
    },
    {
      id: "biotic",
      name: "Biotic",
      color: "var(--c-biotic)",
      lag: null,
      f1: "77.7%",
      desc: "Multi-month bark beetle & insect decline in Central Europe. The onset can span several satellite passes.",
    },
  ];

  /* ==================== HERO LIVE REAL-IMAGERY HOTSPOT STAGE ==================== */
  const SCENES = [
    {
      id: "harz",
      tile: "32UNC",
      name: "Harz Bark Beetle",
      region: "Germany · 51.72°N, 10.37°E",
      color: "var(--c-biotic)",
      beforeYear: "2018",
      years: ["2019", "2020", "2021", "2023"],
      desc: "Biotic bark-beetle outbreak followed by salvage logging across mountain ridges",
    },
    {
      id: "landiras",
      tile: "30TXQ",
      name: "Landiras Wildfire (2022)",
      region: "Bordeaux · 44.55°N, 0.48°W",
      color: "var(--c-wildfire)",
      beforeYear: "2021",
      years: ["2022", "2023", "2024", "2025"],
      desc: "2022 mega-wildfire scar surrounded by geometric pine clear cuts",
    },
    {
      id: "vaia",
      tile: "32TPR",
      name: "Vaia Windthrow",
      region: "Dolomites · 45.96°N, 11.58°E",
      color: "var(--c-wind)",
      beforeYear: "2017",
      years: ["2018", "2019", "2020", "2020 Q4"],
      desc: "Alpine storm windthrow corridors followed by sanitation salvage logging",
    },
    {
      id: "landes",
      tile: "30TXR",
      name: "Landes Clear Cuts",
      region: "France · 45.24°N, 1.05°W",
      color: "var(--c-clearcut)",
      beforeYear: "2020",
      years: ["2021", "2022", "2023", "2024"],
      desc: "Managed maritime-pine clear cuts & thinning aligned to forestry roads",
    },
  ];

  let sceneIdx = 0;
  let stepIdx = 0; // 0 = undisturbed pre-year, 1..4 = post-disturbance years
  let stageAuto = !matchMedia("(prefers-reduced-motion: reduce)").matches;
  let wipePct = 42;
  let dragging = false;
  let autoClock = 0;

  const imgBase = document.getElementById("stage-img-base");
  const imgPred = document.getElementById("stage-img-pred");
  const clipEl = document.getElementById("stage-clip");
  const scanEl = document.getElementById("stage-scanline");
  const feedId = document.getElementById("stage-feed-id");
  const lblLeft = document.getElementById("stage-label-left");
  const lblRight = document.getElementById("stage-label-right");
  const toastDot = document.getElementById("toast-dot");
  const toastTitle = document.getElementById("toast-title");
  const toastSub = document.getElementById("toast-sub");
  const stepsHost = document.getElementById("st-steps");
  const thumbsHost = document.getElementById("stage-thumbs");
  const viewport = document.getElementById("stage-viewport");

  function setWipe(pct) {
    wipePct = Math.max(4, Math.min(96, pct));
    viewport.setAttribute("aria-valuenow", Math.round(wipePct));
    if (clipEl) clipEl.style.clipPath = `inset(0 0 0 ${wipePct}%)`;
    if (scanEl) scanEl.style.left = `${wipePct}%`;
  }

  function applyScene(idx, st = stepIdx) {
    sceneIdx = idx;
    stepIdx = st;
    const s = SCENES[idx];
    const allYears = [s.beforeYear, ...s.years];
    const yr = allYears[st];
    const isPre = st === 0;
    const s2Src = isPre ? `assets/scenes/${s.id}_before.jpg` : `assets/scenes/${s.id}_s2_${st - 1}.jpg`;

    // Left of divider: current year's Sentinel-2 only; Right of divider: same year's S2 + ODADi predictions
    if (imgBase.getAttribute("src") !== s2Src) imgBase.src = s2Src;
    if (imgPred) {
      if (isPre) {
        imgPred.classList.add("hidden");
      } else {
        imgPred.src = `assets/scenes/${s.id}_pred_${st - 1}.webp`;
        imgPred.classList.remove("hidden");
      }
    }
    if (feedId) feedId.textContent = `${s.tile} · ${s.name.toUpperCase()}`;
    if (lblLeft) lblLeft.textContent = `SENTINEL-2 · ${yr}`;
    if (lblRight) lblRight.textContent = isPre ? `REFERENCE (${yr})` : `S2 + ODADi ALERTS (${yr})`;
    if (toastDot) toastDot.style.background = isPre ? "var(--accent)" : s.color;
    if (toastTitle) toastTitle.textContent = isPre ? `${yr} · REFERENCE IMAGE` : `${yr} IMAGERY · ${s.name.toUpperCase()}`;
    if (toastSub)
      toastSub.textContent = `${s.region} · ${isPre ? "Healthy forest canopy prior to disturbance" : s.desc}`;

    if (stepsHost) {
      stepsHost.innerHTML = allYears
        .map(
          (y, i) =>
            `<button type="button" class="st-step ${i === st ? "active" : ""}" data-st="${i}">${i === 0 ? y + " (pre)" : y}</button>`,
        )
        .join("");
      stepsHost.querySelectorAll(".st-step").forEach((btn) => {
        btn.addEventListener("click", () => {
          stageAuto = false;
          updatePlayBtn();
          applyScene(sceneIdx, parseInt(btn.dataset.st, 10));
        });
      });
    }
    if (thumbsHost) {
      thumbsHost.querySelectorAll(".thumb-btn").forEach((b, i) => b.classList.toggle("active", i === idx));
    }
  }

  if (thumbsHost) {
    thumbsHost.innerHTML = SCENES.map(
      (s, i) => `
      <button type="button" class="thumb-btn ${i === 0 ? "active" : ""}" style="--c:${s.color}" data-idx="${i}">
        <img src="assets/scenes/${s.id}_thumb.webp" alt="${s.name}" />
        <span class="thumb-lbl">${s.name}</span>
      </button>`,
    ).join("");
    thumbsHost.querySelectorAll(".thumb-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        autoClock = 0;
        applyScene(parseInt(btn.dataset.idx, 10), stageAuto ? 0 : 4);
        if (!stageAuto) setWipe(42);
      });
    });
  }

  const playBtn = document.getElementById("stage-play");
  let visible = false;
  let frame;
  let lastT;
  function updatePlayBtn() {
    cancelAnimationFrame(frame);
    if (visible && stageAuto) {
      lastT = performance.now();
      frame = requestAnimationFrame(tickStage);
    }
    if (playBtn) playBtn.textContent = stageAuto ? "Pause" : "Auto";
  }
  playBtn?.addEventListener("click", () => {
    if (!stageAuto) autoClock = stepIdx * 2.4;
    stageAuto = !stageAuto;
    updatePlayBtn();
  });

  function pointerToPct(ev) {
    const r = viewport.getBoundingClientRect();
    const x = (ev.touches ? ev.touches[0].clientX : ev.clientX) - r.left;
    return (x / r.width) * 100;
  }
  if (viewport) {
    viewport.addEventListener("pointerdown", (e) => {
      dragging = true;
      stageAuto = false;
      updatePlayBtn();
      viewport.setPointerCapture(e.pointerId);
      setWipe(pointerToPct(e));
    });
    viewport.addEventListener("pointermove", (e) => {
      if (dragging) setWipe(pointerToPct(e));
    });
    viewport.addEventListener("lostpointercapture", () => (dragging = false));
  }

  // Smooth cinematic timelapse: pre-disturbance year -> 4 post-disturbance years across all 4 hotspots
  updatePlayBtn();
  viewport.addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    stageAuto = false;
    updatePlayBtn();
    setWipe(wipePct + (e.key === "ArrowLeft" ? -5 : 5));
  });
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    updatePlayBtn();
  }).observe(viewport);
  applyScene(0, 0);
  setWipe(42);
  function tickStage(now) {
    const dt = Math.min(0.1, (now - lastT) / 1000);
    lastT = now;
    if (visible && stageAuto && !dragging) {
      autoClock += dt;
      // Sweep the wipe divider smoothly across 14%..82%
      const pct = 48 - 34 * Math.cos(autoClock * 1.0);
      setWipe(pct);
      const nextStep = Math.floor(autoClock / 2.4);
      if (nextStep >= 5) {
        autoClock = 0;
        applyScene((sceneIdx + 1) % SCENES.length, 0);
      } else if (nextStep !== stepIdx) {
        applyScene(sceneIdx, nextStep);
      }
    }
    frame = requestAnimationFrame(tickStage);
  }

  /* ==================== SECTION 01: 6-AGENT REAL CHIP GALLERY ==================== */
  const gallery = document.getElementById("chip-gallery");
  gallery.innerHTML = CASES.map(
    (c) => `
    <article class="chip-card" style="--c:${c.color}">
      <div class="cc-head">
        <span class="cc-name"><span class="cc-dot"></span>${c.name}</span>
        <span class="cc-stat">1-year F1 <strong>${c.f1}</strong><br>Median lag ${c.lag ?? "N/A"}</span>
      </div>
      <div class="cc-grid">
        <div class="cc-tile"><img data-src="assets/chips/${c.id}_before.png" alt="${c.name} before" loading="lazy"/><span>Before S2</span></div>
        <div class="cc-tile"><img data-src="assets/chips/${c.id}_after.png" alt="${c.name} after" loading="lazy"/><span>After S2</span></div>
        <div class="cc-tile"><img data-src="assets/chips/${c.id}_fordead.png" alt="${c.name} FORDEAD" loading="lazy"/><span>FORDEAD</span></div>
        <div class="cc-tile"><img data-src="assets/chips/${c.id}_ourss2.png" alt="${c.name} Ours S2" loading="lazy"/><span>Ours (S2)</span></div>
      </div>
      <p class="cc-desc">${c.desc}</p>
    </article>`,
  ).join("");

  const mobile = matchMedia("(max-width: 640px)");
  const stages = document.querySelectorAll(".pipe-card");
  const sequence = document.getElementById("sequence");
  const strip = document.getElementById("sequence-strip");
  const play = document.getElementById("sequence-play");
  const dates = [
    "2017-05-23", "2017-06-02", "2017-06-29", "2017-07-24",
    "2018-05-15", "2018-06-07", "2018-06-29", "2018-07-27",
  ];
  const passLabels = dates.map(date => new Date(date).toLocaleDateString("en-GB", {
    day: "numeric", month: "short", year: "numeric", timeZone: "UTC",
  }));
  const comparison = sequence.querySelector(".compare-years");
  const pair = sequence.querySelector(".feature-pair");
  const modes = document.querySelectorAll("#feature-mode button");
  let current = 5;
  let playing = false;
  let visibleSequence = false;
  let timer;

  function showPass(index) {
    const dateLabel = document.getElementById("sequence-date");
    const comparing = sequence.dataset.stage === "contrast";
    current = sequence.dataset.stage === "memory" ? index : (index % 4) + 4;
    dateLabel.textContent = comparing
      ? passLabels[current - 4] + " ↔ " + passLabels[current]
      : passLabels[current];
    strip.style.setProperty("--position", (current % 4) * 12.5 + "%");
    strip.querySelectorAll("button").forEach((button, i) => {
      button.setAttribute("aria-pressed", i === current || (comparing && i === current - 4));
    });
    const images = (comparing ? comparison : pair).querySelectorAll("img");
    const mode = modes[0].getAttribute("aria-pressed") === "true" ? "pca" : "rgb";
    images[0].src = `assets/site377/${dates[current]}-${comparing ? mode : "rgb"}.webp`;
    images[1].src = `assets/site377/${dates[comparing ? current - 4 : current]}-${comparing ? mode : "pca"}.webp`;
  }

  function setPlayback(on) {
    clearInterval(timer);
    playing = on;
    play.textContent = on ? "Pause" : "Play";
    if (on && visibleSequence && !document.hidden) {
      timer = setInterval(() => showPass((current + 1) % 8), sequence.dataset.stage === "encoding" ? 2800 : 1800);
    }
  }

  for (let i = 0; i < 8; i++) {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-label", passLabels[i]);
    button.innerHTML = `<span class="gru">GRU</span><img loading="lazy" alt="" src="assets/site377/${dates[i]}-pca.webp">
      <span class="encoder">E</span><img loading="lazy" alt="" src="assets/site377/${dates[i]}-rgb.webp">`;
    button.onclick = () => {
      setPlayback(false);
      showPass(i);
    };
    strip.append(button);
  }
  play.onclick = () => setPlayback(!playing);
  for (const button of modes) {
    button.onclick = () => {
      for (const item of modes) item.setAttribute("aria-pressed", item === button);
      showPass(current);
    };
  }
  new IntersectionObserver(([entry]) => {
    visibleSequence = entry.isIntersecting;
    setPlayback(playing);
  }).observe(sequence);
  document.addEventListener("visibilitychange", () => setPlayback(playing));

  function selectStage(selected) {
    const name = selected.dataset.stage;
    if (sequence.dataset.stage === name) return;
    sequence.dataset.stage = name;
    for (const stage of stages) {
      stage.setAttribute("aria-pressed", stage === selected);
      if (stage.dataset.stage !== "encoding") document.getElementById(stage.dataset.stage).hidden = stage !== selected;
    }
    sequence.hidden = name === "confirmation";
    pair.hidden = name === "contrast";
    comparison.hidden = !pair.hidden;
    const extra = sequence.querySelector("details");
    extra.hidden = name !== "memory";
    extra.open = false;
    if (!sequence.hidden) showPass(name === "contrast" ? current : 0);
    setPlayback(!sequence.hidden && !matchMedia("(prefers-reduced-motion: reduce)").matches);
  }
  selectStage(document.querySelector('.pipe-card[aria-pressed="true"]'));
  stages.forEach((stage) => stage.addEventListener("click", () => selectStage(stage)));

  for (const track of document.querySelectorAll(".slides")) {
    const cards = track.querySelectorAll(":scope > :not(.pipe-arrow)");
    const controls = document.createElement("div");
    controls.className = "slide-controls";
    const dots = Array.from(cards, (card, i) => {
      const dot = document.createElement("button");
      dot.type = "button";
      dot.setAttribute("aria-label", `${track.dataset.label} ${i + 1} of ${cards.length}`);
      dot.onclick = () => track.scrollTo({ left: card.offsetLeft - cards[0].offsetLeft });
      controls.append(dot);
      return dot;
    });
    track.after(controls);
    let active;
    function sync() {
      if (!mobile.matches) return;
      const step = cards[1].offsetLeft - cards[0].offsetLeft;
      const current = Math.max(0, Math.min(cards.length - 1, Math.round(track.scrollLeft / step)));
      if (cards[current].matches(".pipe-card")) selectStage(cards[current]);
      if (active === dots[current]) return;
      active?.removeAttribute("aria-current");
      active = dots[current];
      active.setAttribute("aria-current", "true");
    }
    track.addEventListener("scroll", sync, { passive: true });
    new ResizeObserver(() => {
      const selected = track.querySelector('.pipe-card[aria-pressed="true"]');
      if (mobile.matches && selected) {
        track.scrollTo({ left: selected.offsetLeft - cards[0].offsetLeft, behavior: "instant" });
      }
      sync();
    }).observe(track);
  }

  for (const toggle of document.querySelectorAll(".bib-toggle")) {
    toggle.onclick = () => {
      const open = toggle.getAttribute("aria-expanded") !== "true";
      toggle.setAttribute("aria-expanded", open);
      toggle.textContent = open ? "Hide BibTeX" : "View BibTeX";
    };
  }

  // Site 1751, centre pixel. Saved class probabilities are quantized in steps of 1/250.
  const passes = document.getElementById("passes");
  const observations = [
    ["08-01", 0], ["08-06", 0], ["08-11", 0], ["08-26", 2],
    ["09-05", 246], ["09-20", 249], ["09-25", 249],
  ];
  for (const [day, value] of observations) {
    const date = "2022-" + day;
    const label = new Date(date).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
    const button = document.createElement("button");
    button.type = "button";
    button.innerHTML = `<img loading="lazy" alt="" src="assets/site1751/${date}.webp">${label.replace(" ", "<br>")}`;
    button.onclick = () => {
      for (const item of passes.children) item.setAttribute("aria-pressed", item === button);
      document.getElementById("pass-frame").src = button.firstElementChild.src;
      document.getElementById("pass-date").textContent = "Site 1751 · " + label + " 2022";
      document.getElementById("pass-score").value = value / 250 * 100 + "%";
    };
    passes.append(button);
  }
  passes.children[4].click();

  const divider = document.querySelector(".year-pair input");
  divider.onpointerdown = () => setPlayback(false);
  divider.oninput = () => divider.parentElement.style.setProperty("--split", divider.value + "%");

  /* ==================== SECTION 03: STREAMING ALERT FILTER SIMULATOR ==================== */
  const SIM_DATA = {
    wind: {
      eventDay: 90,
      days: [
        7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 91, 98, 105, 112, 119, 126, 133, 140, 147, 154, 161, 168,
      ],
      probs: [
        0.04, 0.06, 0.05, 0.09, 0.62, 0.08, 0.05, 0.07, 0.06, 0.04, 0.08, 0.11, 0.58, 0.76, 0.84, 0.88, 0.85, 0.81,
        0.78, 0.74, 0.7, 0.65, 0.61, 0.58,
      ],
    },
    biotic: {
      eventDay: 60,
      days: [
        7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 91, 98, 105, 112, 119, 126, 133, 140, 147, 154, 161, 168,
      ],
      probs: [
        0.05, 0.07, 0.06, 0.12, 0.14, 0.19, 0.24, 0.31, 0.42, 0.36, 0.52, 0.59, 0.48, 0.64, 0.71, 0.77, 0.8, 0.83,
        0.85, 0.82, 0.79, 0.76, 0.72, 0.68,
      ],
    },
    clean: {
      eventDay: null,
      days: [
        7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 91, 98, 105, 112, 119, 126, 133, 140, 147, 154, 161, 168,
      ],
      probs: [
        0.04, 0.06, 0.05, 0.54, 0.09, 0.06, 0.04, 0.08, 0.05, 0.07, 0.68, 0.34, 0.07, 0.05, 0.04, 0.08, 0.06, 0.05,
        0.07, 0.05, 0.06, 0.04, 0.05, 0.06,
      ],
    },
  };
  let simKey = "wind";

  function themeColors() {
    const css = getComputedStyle(body);
    const color = name => css.getPropertyValue('--' + name).trim();
    return {
      ink: color('ink'), muted: color('muted'), grid: color('border'),
      accent: color('accent'), amber: color('amber'), danger: color('danger'),
      sky: color('c-wind'), cardBg: color('surface-solid')
    };
  }

  function renderSim() {
    const host = document.getElementById("sim-chart");
    const st = document.getElementById("sim-status");
    const etaEl = document.getElementById("sim-eta");
    const muEl = document.getElementById("sim-mu");
    if (!host || !etaEl || !muEl) return;

    const eta = parseFloat(etaEl.value);
    const mu = parseInt(muEl.value, 10);
    document.getElementById("sim-eta-v").textContent = eta.toFixed(2);
    document.getElementById("sim-mu-v").textContent = String(mu);

    const sc = SIM_DATA[simKey];
    const C = themeColors();
    let cnt = 0,
      alertIdx = -1,
      resting = false;
    const counters = [];
    for (let i = 0; i < sc.probs.length; i++) {
      if (resting) {
        counters.push(0);
        continue;
      }
      cnt = sc.probs[i] > eta ? cnt + 1 : Math.max(0, cnt - 1);
      counters.push(cnt);
      if (cnt >= mu) {
        alertIdx = i;
        resting = true;
      }
    }

    if (alertIdx === -1) {
      st.innerHTML =
        sc.eventDay === null
          ? `<span class="st-ok">TRUE NEGATIVE</span><span>0 false alarms</span>`
          : '<span class="st-bad">MISSED (FN)</span><span>Lower η or μ</span>';
    } else {
      const ad = sc.days[alertIdx];
      if (sc.eventDay === null || ad < sc.eventDay - 14) {
        st.innerHTML = `<span class="st-bad">FALSE POSITIVE</span><span>Fired at day ${ad}</span>`;
      } else {
        const lag = ad - sc.eventDay;
        st.innerHTML = `<span class="st-ok">TRUE POSITIVE</span><span>Lag: +${lag} d (365d rest)</span>`;
      }
    }

    const W = Math.max(332, Math.min(860, host.clientWidth)),
      H = 225,
      pL = 46,
      pR = 20,
      pT = 22,
      pB = 34;
    const cw = W - pL - pR,
      ch = H - pT - pB;
    const stepX = cw / sc.probs.length;
    const bw = stepX * 0.56;
    const y = (v) => pT + ch * (1 - v);

    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:245px">`;
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      svg += `<line x1="${pL}" y1="${y(v)}" x2="${W - pR}" y2="${y(v)}" stroke="${C.grid}"/>`;
      svg += `<text x="${pL - 8}" y="${y(v) + 4}" text-anchor="end" fill="${C.muted}" font-size="10" font-family="JetBrains Mono, monospace">${v.toFixed(2)}</text>`;
    }

    if (sc.eventDay !== null) {
      const ex =
        pL + ((sc.eventDay - sc.days[0]) / (sc.days[sc.days.length - 1] - sc.days[0])) * (cw - stepX) + stepX / 2;
      svg += `<line x1="${ex}" y1="${pT}" x2="${ex}" y2="${pT + ch}" stroke="${C.amber}" stroke-dasharray="4 3" stroke-width="1.5"/>`;
      svg += `<text x="${ex + 5}" y="${pT + 10}" fill="${C.amber}" font-size="10" font-weight="700" font-family="JetBrains Mono, monospace">ONSET d${sc.eventDay}</text>`;
    }

    if (alertIdx >= 0) {
      const ax = pL + alertIdx * stepX + stepX / 2;
      svg += `<rect x="${ax}" y="${pT}" width="${W - pR - ax}" height="${ch}" fill="${C.accent}" opacity="0.08"/>`;
    }

    sc.probs.forEach((p, i) => {
      const x = pL + i * stepX + (stepX - bw) / 2;
      const over = p > eta;
      const post = alertIdx !== -1 && i > alertIdx;
      const fill = post ? C.muted : over ? C.accent : C.muted;
      const op = post ? 0.25 : over ? 0.88 : 0.34;
      svg += `<rect x="${x}" y="${y(p)}" width="${bw}" height="${pT + ch - y(p)}" rx="3" fill="${fill}" opacity="${op}"/>`;
      if (counters[i] > 0) {
        svg += `<text x="${x + bw / 2}" y="${Math.max(pT + 11, y(p) - 5)}" text-anchor="middle" fill="${C.ink}" font-size="10" font-weight="700" font-family="JetBrains Mono, monospace">${counters[i]}</text>`;
      }
      if (i % 3 === 0) {
        svg += `<text x="${x + bw / 2}" y="${H - 10}" text-anchor="middle" fill="${C.muted}" font-size="10" font-family="JetBrains Mono, monospace">d${sc.days[i]}</text>`;
      }
    });

    svg += `<line x1="${pL}" y1="${y(eta)}" x2="${W - pR}" y2="${y(eta)}" stroke="${C.danger}" stroke-width="1.6" stroke-dasharray="6 4"/>`;
    svg += `<text x="${W - pR - 4}" y="${y(eta) - 5}" text-anchor="end" fill="${C.danger}" font-size="10" font-weight="700" font-family="JetBrains Mono, monospace">η = ${eta.toFixed(1)}</text>`;

    if (alertIdx >= 0) {
      const ax = pL + alertIdx * stepX + stepX / 2;
      const isFP = sc.eventDay === null || sc.days[alertIdx] < sc.eventDay - 14;
      const col = isFP ? C.danger : C.accent;
      svg += `<line x1="${ax}" y1="${pT}" x2="${ax}" y2="${pT + ch}" stroke="${col}" stroke-width="2"/>`;
      svg += `<circle cx="${ax}" cy="${pT + 27}" r="5" fill="${col}"/>`;
      svg += `<text text-anchor="${ax > W - 140 ? "end" : "start"}" x="${ax > W - 140 ? ax - 9 : ax + 9}" y="${pT + 31}" fill="${col}" font-size="10.5" font-weight="700" font-family="JetBrains Mono, monospace">${isFP ? "FALSE ALERT" : "ALERT FIRED"} (μ=${mu})</text>`;
    }

    svg += `</svg>`;
    host.innerHTML = svg;
  }

  document.getElementById("sim-eta")?.addEventListener("input", renderSim);
  document.getElementById("sim-mu")?.addEventListener("input", renderSim);
  document.querySelectorAll("#sim-scenarios button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#sim-scenarios button").forEach((b) => b.classList.toggle("active", b === btn));
      simKey = btn.dataset.sc;
      renderSim();
    });
  });

  /* ==================== SECTION 04: TABLE 1 (PRODUCT / BASELINES / OUR MODELS, DEFAULT S2) ==================== */
  const TABLE1 = [
    // Published Products (shown across all sensor tabs for reference)
    {
      group: "Published Products",
      cat: "product",
      model: "EFDA v2 †",
      input: "Landsat",
      frozen: false,
      f60: null,
      f1y: 50.7,
      m60: null,
      m1y: 29.9,
      lag: 228,
    },
    {
      group: "Published Products",
      cat: "product",
      model: "Hansen GFC †",
      input: "Landsat",
      frozen: false,
      f60: null,
      f1y: 63.6,
      m60: null,
      m1y: null,
      lag: 195,
    },
    // NRT Baselines
    {
      group: "NRT Baselines",
      cat: "s1",
      model: "EWMA \u2021",
      input: "S1 VH",
      frozen: false,
      f60: 8.5,
      f1y: 15.7,
      m60: null,
      m1y: null,
      lag: 84,
    },
    {
      group: "NRT Baselines",
      cat: "s2",
      model: "SITS-BERT",
      input: "S2",
      frozen: false,
      f60: 6.4,
      f1y: 16.3,
      m60: null,
      m1y: null,
      lag: 155,
    },
    {
      group: "NRT Baselines",
      cat: "s2",
      model: "COLD",
      input: "S2",
      frozen: false,
      f60: 6.5,
      f1y: 15.9,
      m60: null,
      m1y: null,
      lag: 203,
    },
    {
      group: "NRT Baselines",
      cat: "s2",
      model: "CUSUM \u2021",
      input: "S2 NDMI",
      frozen: false,
      f60: 12.5,
      f1y: 20.9,
      m60: null,
      m1y: null,
      lag: 72,
    },
    {
      group: "NRT Baselines",
      cat: "s2",
      model: "MOSUM \u2021",
      input: "S2 NBR",
      frozen: false,
      f60: 17.8,
      f1y: 28.6,
      m60: null,
      m1y: null,
      lag: 65,
    },
    {
      group: "NRT Baselines",
      cat: "hls",
      model: "DIST-HLS",
      input: "HLS",
      frozen: false,
      f60: 31.8,
      f1y: 57,
      m60: null,
      m1y: null,
      lag: 82,
    },
    {
      group: "NRT Baselines",
      cat: "s2",
      model: "S-CCD \u2021",
      input: "S2",
      frozen: false,
      f60: 32.5,
      f1y: 43.9,
      m60: null,
      m1y: null,
      lag: 35,
    },
    {
      group: "NRT Baselines",
      cat: "s2",
      model: "CCDC \u2021",
      input: "S2 B12",
      frozen: false,
      f60: 35.9,
      f1y: 52.6,
      m60: null,
      m1y: null,
      lag: 53,
    },
    {
      group: "NRT Baselines",
      cat: "s1",
      model: "RADD ‡",
      input: "S1",
      frozen: false,
      f60: 4.9,
      f1y: 18.6,
      m60: null,
      m1y: null,
      lag: 176,
    },
    {
      group: "NRT Baselines",
      cat: "s1",
      model: "DIST-S1",
      input: "S1",
      frozen: false,
      f60: 14.2,
      f1y: 36.5,
      m60: null,
      m1y: null,
      lag: 125,
    },
    {
      group: "NRT Baselines",
      cat: "s2",
      model: "IQR ‡",
      input: "S2 NBR",
      frozen: false,
      f60: 35.9,
      f1y: 55.3,
      m60: null,
      m1y: null,
      lag: 59,
    },
    {
      group: "NRT Baselines",
      cat: "s2",
      model: "FORDEAD ‡",
      input: "S2 CRSWIR",
      frozen: false,
      f60: 45.6,
      f1y: 66.0,
      m60: null,
      m1y: null,
      lag: 50,
    },
    // Our Models
    {
      group: "Our Models",
      cat: "s1",
      model: "MLP on raw",
      input: "S1",
      frozen: false,
      f60: 19.1,
      f1y: 39.1,
      m60: 14.1,
      m1y: 24.1,
      lag: 125,
    },
    {
      group: "Our Models",
      cat: "s1",
      model: "TerraMind",
      input: "S1",
      frozen: true,
      f60: 28.9,
      f1y: 46,
      m60: 20.1,
      m1y: 36.2,
      lag: 56,
    },
    {
      group: "Our Models",
      cat: "s1s2",
      model: "TerraMind",
      input: "S1+S2",
      frozen: true,
      f60: 51.1,
      f1y: 64.8,
      m60: 44.7,
      m1y: 56.4,
      lag: 27,
    },
    {
      group: "Our Models",
      cat: "s2",
      model: "SSL4EO-S12",
      input: "S2",
      frozen: true,
      f60: 21.4,
      f1y: 40.5,
      m60: 16.3,
      m1y: 30.1,
      lag: 80,
    },
    {
      group: "Our Models",
      cat: "s2",
      model: "U-Net on raw",
      input: "S2",
      frozen: false,
      f60: 25.1,
      f1y: 52.6,
      m60: 6.2,
      m1y: 16.9,
      lag: 98,
    },
    {
      group: "Our Models",
      cat: "s2",
      model: "DOFA",
      input: "S2",
      frozen: true,
      f60: 41.7,
      f1y: 59.5,
      m60: 35.2,
      m1y: 50.4,
      lag: 47,
    },
    {
      group: "Our Models",
      cat: "s2",
      model: "BetaEarth",
      input: "S2",
      frozen: true,
      f60: 48.8,
      f1y: 65,
      m60: 39.8,
      m1y: 55,
      lag: 32,
    },
    {
      group: "Our Models",
      cat: "s2",
      model: "TerraMind",
      input: "S2",
      frozen: true,
      f60: 51.4,
      f1y: 68.3,
      m60: 47.4,
      m1y: 60.1,
      lag: 22,
    },
    {
      group: "Our Models",
      cat: "s2",
      model: "GCHM",
      input: "S2",
      frozen: true,
      f60: 53.5,
      f1y: 71.7,
      m60: 49,
      m1y: 63.8,
      lag: 20,
    },
    {
      group: "Our Models",
      cat: "s2",
      model: "SatMAE",
      input: "S2",
      frozen: true,
      f60: 57.2,
      f1y: 73.3,
      m60: 52.6,
      m1y: 63.8,
      lag: 15,
    },
    {
      group: "Our Models",
      cat: "s1",
      model: "UniverSat",
      input: "S1",
      frozen: true,
      f60: 32.6,
      f1y: 50.7,
      m60: 26.6,
      m1y: 39.9,
      lag: 61,
    },
    {
      group: "Our Models",
      cat: "s1",
      model: "OlmoEarth",
      input: "S1",
      frozen: true,
      f60: 35.4,
      f1y: 50.5,
      m60: 28.0,
      m1y: 39.7,
      lag: 41,
    },
    {
      group: "Our Models",
      cat: "s1s2",
      model: "OlmoEarth",
      input: "S1+S2",
      frozen: true,
      f60: 57.5,
      f1y: 69.6,
      m60: 55.5,
      m1y: 64.6,
      lag: 21,
    },
    {
      group: "Our Models",
      cat: "s1s2",
      model: "UniverSat",
      input: "S1+S2",
      frozen: true,
      f60: 58.6,
      f1y: 70.5,
      m60: 55.7,
      m1y: 64.8,
      lag: 15,
    },
    {
      group: "Our Models",
      cat: "s2",
      model: "MLP on raw S2",
      input: "S2",
      frozen: false,
      f60: 53.0,
      f1y: 70.4,
      m60: 45.8,
      m1y: 60.6,
      lag: 30,
    },
    {
      group: "Our Models",
      cat: "s2",
      model: "OlmoEarth",
      input: "S2",
      frozen: true,
      f60: 57.2,
      f1y: 71.6,
      m60: 56.9,
      m1y: 67.6,
      lag: 10,
    },
    {
      group: "Our Models",
      cat: "s2",
      model: "UniverSat",
      input: "S2",
      frozen: true,
      f60: 58.6,
      f1y: 74.3,
      m60: 56.5,
      m1y: 67.4,
      lag: 13,
    },
  ];
  let tblFilter = "s2",
    tblSort = null;

  const more = document.getElementById("more-models");
  const landscape = document.getElementById("landscape");
  const expand = document.getElementById("expand-table");
  const filters = document.getElementById("tbl-filter");
  const tableWrap = document.querySelector(".tbl-wrap");
  expand.onclick = () => {
    landscape.querySelector("form").before(filters);
    landscape.querySelector(".landscape-view").append(tableWrap);
    landscape.showModal();
    renderTable();
    tableWrap.scrollTo(0, 0);
  };
  landscape.addEventListener("close", () => {
    expand.after(filters);
    more.before(tableWrap);
    renderTable();
  });

  more.onclick = () => {
    const expanded = more.getAttribute("aria-expanded") !== "true";
    more.setAttribute("aria-expanded", expanded);
    renderTable();
    if (!expanded) document.getElementById("tbl-filter").scrollIntoView({ block: "center" });
  };
  mobile.addEventListener("change", renderTable);

  function renderTable() {
    const tbl = document.getElementById("tbl-main");
    if (!tbl) return;
    let rows = TABLE1.filter((r) => tblFilter === "all" || r.cat === "product" || r.cat === tblFilter);
    const sort = tblSort ?? (mobile.matches || landscape.open ? { k: "f1y", d: "desc" } : null);
    if (sort) {
      const { k, d } = sort;
      rows = [...rows].sort((a, b) => {
        if (a[k] == null && b[k] == null) return 0;
        if (a[k] == null) return 1;
        if (b[k] == null) return -1;
        return d === "desc" ? b[k] - a[k] : a[k] - b[k];
      });
    }
    const expanded = more.getAttribute("aria-expanded") === "true";
    more.hidden = rows.length <= 5;
    more.textContent = expanded ? "Show top 5" : `Show all ${rows.length} models`;
    if (mobile.matches && !landscape.open && !expanded) rows = rows.slice(0, 5);
    const best = { f60: 58.6, f1y: 74.3, m60: 56.9, m1y: 67.6, lag: 10 };
    const cols = [
      { k: null, l: "Model" },
      { k: null, l: "Input" },
      { k: "f60", l: "Det F1 @60d" },
      { k: "f1y", l: "Det F1 @1y" },
      { k: "m60", l: "Attrib mF1 @60d" },
      { k: "m1y", l: "Attrib mF1 @1y" },
      { k: "lag", l: "Lag (d)" },
    ];
    let html = `<thead><tr>${cols
      .map((c) => {
        const on = sort && sort.k === c.k;
        const arr = on ? (sort.d === "desc" ? " ↓" : " ↑") : "";
        return `<th class="${on ? "sort-on" : ""}" ${c.k ? `data-s="${c.k}" tabindex="0" aria-sort="${on ? (sort.d === "desc" ? "descending" : "ascending") : "none"}"` : ""}>${c.l}${arr}</th>`;
      })
      .join("")}</tr></thead><tbody>`;
    let lg = null;
    for (const r of rows) {
      if (!sort && r.group !== lg) {
        html += `<tr class="grp"><td colspan="7">${r.group}</td></tr>`;
        lg = r.group;
      }
      const td = (v, k, low = false) => {
        if (v == null) return `<td style="color:var(--muted)">—</td>`;
        const b = v === best[k];
        const n = !b && (low ? v <= best[k] + 5 : v >= best[k] - 2.0);
        return `<td style="--score:${low ? v / 2.28 : v}%" class="${b ? "best" : n ? "near" : ""}">${k === "lag" ? v : v.toFixed(1)}</td>`;
      };
      html += `<tr><td>${r.frozen ? '<span class="ice">&#10052;</span>' : ""}<strong>${r.model}</strong></td><td><span class="chip-s">${r.input}</span></td>${td(r.f60, "f60")}${td(r.f1y, "f1y")}${td(r.m60, "m60")}${td(r.m1y, "m1y")}${td(r.lag, "lag", true)}</tr>`;
    }
    tbl.innerHTML = html + "</tbody>";
    tbl.querySelectorAll("th[data-s]").forEach((th) => {
      th.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          th.click();
          tbl.querySelector('[data-s="' + th.dataset.s + '"]').focus();
        }
      });
      th.addEventListener("click", () => {
        const k = th.dataset.s;
        const first = k === "lag" ? "asc" : "desc";
        if (sort?.k !== k) tblSort = { k, d: first };
        else if (sort.d === first) tblSort = { k, d: first === "asc" ? "desc" : "asc" };
        else tblSort = null;
        renderTable();
      });
    });
  }
  document.querySelectorAll("#tbl-filter button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#tbl-filter button").forEach((b) => b.classList.toggle("active", b === btn));
      tableWrap.scrollTo(0, 0);
      tblFilter = btn.dataset.f;
      tblSort = null;
      renderTable();
    });
  });

  /* ==================== CHARTS (PARETO, PER-CLASS, KNN, LOW-DATA, ABLATIONS, COST) ==================== */
  const PC_DATA = {
    labels: ["Clear cut", "Thinning", "Salvage", "Wildfire", "Wind", "Biotic"],
    f1_1y: {
      Olmo: [72.7, 40.8, 59.2, 88.7, 66.8, 77.7],
      Univ: [69.6, 38.4, 62.2, 89.5, 63.4, 81.0],
      Raw: [61.0, 34.8, 48.7, 86.8, 57.0, 75.3],
    },
    f1_60d: {
      Olmo: [62.6, 21.8, 44.3, 84.8, 54.9, 73.3],
      Univ: [57.2, 16.9, 49.1, 83.7, 54.1, 77.8],
      Raw: [42.6, 15.2, 32.2, 78.6, 34.4, 72.0],
    },
    lag: { Olmo: [2, 44.5, 20, 5, 12, null], Univ: [5, 68, 21, 7, 12, null], Raw: [25, 77, 30, 12, 50, null] },
  };
  let pcMode = "f1_1y";
  function renderPerClass() {
    const host = document.getElementById("chart-perclass");
    if (!host) return;
    const C = themeColors();
    const d = PC_DATA[pcMode];
    const maxV = pcMode === "lag" ? 85 : 100;
    const W = Math.max(344, Math.min(480, host.clientWidth)),
      H = 285,
      pL = 36,
      pR = 14,
      pT = 26,
      pB = 34;
    const cw = W - pL - pR,
      ch = H - pT - pB;
    const y = (v) => pT + ch * (1 - v / maxV);
    const gw = cw / 6,
      bw = gw * 0.23;
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%">`;
    svg += `<g font-size="10" fill="${C.muted}">
      <rect x="${pL}" y="5" width="9" height="9" rx="2" fill="${C.accent}"/><text x="${pL + 13}" y="13">OlmoEarth S2</text>
      <rect x="${pL + 100}" y="5" width="9" height="9" rx="2" fill="${C.sky}"/><text x="${pL + 113}" y="13">UniverSat S2</text>
      <rect x="${pL + 196}" y="5" width="9" height="9" rx="2" fill="${C.muted}"/><text x="${pL + 209}" y="13">MLP raw S2</text>
    </g>`;
    for (const t of pcMode === "lag" ? [0, 20, 40, 60, 80] : [0, 25, 50, 75, 100]) {
      svg += `<line x1="${pL}" y1="${y(t)}" x2="${W - pR}" y2="${y(t)}" stroke="${C.grid}"/>`;
      svg += `<text x="${pL - 6}" y="${y(t) + 3.5}" text-anchor="end" fill="${C.muted}" font-size="9.5" font-family="JetBrains Mono, monospace">${t}</text>`;
    }
    PC_DATA.labels.forEach((lbl, i) => {
      const gx = pL + i * gw + gw * 0.14;
      [d.Olmo[i], d.Univ[i], d.Raw[i]].forEach((v, j) => {
        if (v == null) return;
        const col = [C.accent, C.sky, C.muted][j];
        svg += `<rect x="${gx + j * (bw + 2)}" y="${y(v)}" width="${bw}" height="${pT + ch - y(v)}" rx="2" fill="${col}"><title>${lbl}: ${v}</title></rect>`;
      });
      svg += `<text x="${pL + i * gw + gw / 2}" y="${H - 12}" text-anchor="middle" fill="${C.muted}" font-size="10">${lbl}</text>`;
    });
    host.innerHTML = svg + "</svg>";
  }
  document.querySelectorAll("#pc-seg button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#pc-seg button").forEach((b) => b.classList.toggle("active", b === btn));
      pcMode = btn.dataset.m;
      renderPerClass();
    });
  });

  const KNN = [
    {
      n: "OlmoEarth (temp.)",
      k: { f60: 45.7, f1y: 64.5, m60: 38.0, m1y: 53.3 },
      r: { f60: 57.2, f1y: 71.6, m60: 56.9, m1y: 67.6 },
      t: true,
    },
    {
      n: "UniverSat (temp.)",
      k: { f60: 42.1, f1y: 68.5, m60: 31.5, m1y: 49.0 },
      r: { f60: 58.6, f1y: 74.3, m60: 56.5, m1y: 67.4 },
      t: true,
    },
    {
      n: "OlmoEarth",
      k: { f60: 42.6, f1y: 62.3, m60: 33.8, m1y: 49.3 },
      r: { f60: 57.2, f1y: 71.6, m60: 56.9, m1y: 67.6 },
    },
    {
      n: "UniverSat",
      k: { f60: 40.5, f1y: 65.1, m60: 30.2, m1y: 48.0 },
      r: { f60: 58.6, f1y: 74.3, m60: 56.5, m1y: 67.4 },
    },
    {
      n: "GCHM",
      k: { f60: 34.5, f1y: 56.5, m60: 22.2, m1y: 38.8 },
      r: { f60: 53.5, f1y: 71.7, m60: 49.0, m1y: 63.8 },
    },
    {
      n: "SatMAE",
      k: { f60: 30.6, f1y: 54.4, m60: 18.0, m1y: 29.2 },
      r: { f60: 57.2, f1y: 73.3, m60: 52.6, m1y: 63.8 },
    },
    { n: "Raw S2 + indices", k: { f60: 30.5, f1y: 54.2, m60: 17.8, m1y: 28.4 }, r: null, raw: true },
    {
      n: "TerraMind",
      k: { f60: 28.4, f1y: 51.0, m60: 18.8, m1y: 31.1 },
      r: { f60: 51.4, f1y: 68.3, m60: 47.4, m1y: 60.1 },
    },
    {
      n: "BetaEarth",
      k: { f60: 24.7, f1y: 53.7, m60: 14.4, m1y: 35.4 },
      r: { f60: 48.8, f1y: 65.0, m60: 39.8, m1y: 55.0 },
    },
    {
      n: "DOFA",
      k: { f60: 9.2, f1y: 23.1, m60: 5.4, m1y: 13.1 },
      r: { f60: 41.7, f1y: 59.5, m60: 35.2, m1y: 50.4 },
    },
    {
      n: "SSL4EO-S12",
      k: { f60: 7.0, f1y: 19.5, m60: 3.5, m1y: 9.9 },
      r: { f60: 21.4, f1y: 40.5, m60: 16.3, m1y: 30.1 },
    },
  ];
  let knnM = "m60";
  function renderKnn() {
    const host = document.getElementById("chart-knn");
    if (!host) return;
    const C = themeColors();
    const sorted = [...KNN].sort((a, b) => b.k[knnM] - a.k[knnM]);
    const W = Math.max(344, Math.min(480, host.clientWidth)),
      rh = 24,
      pL = 128,
      pR = 36,
      pT = 22,
      H = pT + sorted.length * rh + 8;
    const cw = W - pL - pR,
      maxV = knnM.endsWith("1y") ? 80 : 65;
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%">`;
    svg += `<g font-size="10" fill="${C.muted}">
      <rect x="${pL}" y="4" width="9" height="9" rx="2" fill="${C.accent}"/><text x="${pL + 13}" y="12">kNN probe</text>
      <circle cx="${pL + 116}" cy="8.5" r="4" fill="none" stroke="${C.ink}" stroke-width="1.8"/><text x="${pL + 125}" y="12">Trained RNN</text>
    </g>`;
    sorted.forEach((d, i) => {
      const y = pT + i * rh;
      const kw = (d.k[knnM] / maxV) * cw;

      const col = d.raw ? C.amber : C.accent;
      svg += `<text x="${pL - 8}" y="${y + 13}" text-anchor="end" fill="${d.raw ? C.amber : d.t ? C.accent : C.ink}" font-size="10.5" font-weight="${d.raw || d.t ? 700 : 500}">${d.n}</text>`;
      svg += `<rect x="${pL}" y="${y + 4}" width="${Math.max(2, kw)}" height="11" rx="2.5" fill="${col}" opacity="${d.t ? 0.95 : 0.72}"/>`;
      svg += `<text x="${pL + kw + 5}" y="${y + 13}" fill="${C.muted}" font-size="9.5" font-family="JetBrains Mono, monospace">${d.k[knnM].toFixed(1)}</text>`;
      if (d.r)
        svg += `<circle cx="${pL + (d.r[knnM] / maxV) * cw}" cy="${y + 9.5}" r="3.6" fill="${C.cardBg}" stroke="${C.ink}" stroke-width="1.8"><title>RNN: ${d.r[knnM].toFixed(1)}%</title></circle>`;
    });
    host.innerHTML = svg + "</svg>";
  }
  document.querySelectorAll("#knn-seg button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#knn-seg button").forEach((b) => b.classList.toggle("active", b === btn));
      knnM = btn.dataset.k;
      renderKnn();
    });
  });

  const costHost = document.getElementById("chart-cost");
  if (costHost) {
    const items = [
      { n: "RNN (GRU) · 2 images/update", g: 55.3, ours: true },
      { n: "Moment-based · 11 images/update", g: 303.5, ours: false },
      { n: "Cross-attention · 11 images/update", g: 307.8, ours: false },
    ];
    costHost.innerHTML = items
      .map(
        (it) => `
      <div class="cost-row">
        <div class="cost-top"><strong>${it.n}</strong><span style="font-family:var(--mono)">${it.g.toFixed(1)} GPU-h</span></div>
        <div class="cost-bar"><div class="cost-fill ${it.ours ? "ours" : "other"}" style="width:${(it.g / 320) * 100}%">${it.ours ? "5.5× faster" : ""}</div></div>
      </div>`,
      )
      .join("");
  }

  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (!target) return;
      const orig = btn.textContent;
      try {
        await navigator.clipboard.writeText(target.textContent.trim());
        btn.textContent = "Copied!";
        setTimeout(() => (btn.textContent = orig), 1800);
      } catch {
        btn.textContent = "Select & copy";
      }
    });
  });

  function redrawAllCharts() {
    renderSim();

    renderPerClass();
    renderKnn();
  }
  for (const [id, draw] of [["sim-chart", renderSim], ["chart-perclass", renderPerClass], ["chart-knn", renderKnn]]) {
    new ResizeObserver(draw).observe(document.getElementById(id));
  }
  renderTable();
  redrawAllCharts();
})();
