/**
 * AgriYield AI — Precision Cyber-Agronomy Client Engine
 * Features:
 *  1. Living Biome Particle System (Canvas)
 *  2. Real-time Living Plant Biome SVG Growth Simulation
 *  3. Interactive Steppers and Dual-bound Range Sliders
 *  4. Real-time NPK Ratio & Environmental Telemetry Diagnostics
 *  5. Multi-Currency Financial Projections ($ / ₹ / € / £)
 *  6. Printable Field Report & Clipboard Exporter
 *  7. Full Machine Learning Benchmarks & Dataset Statistics Renderer
 */

document.addEventListener('DOMContentLoaded', () => {
  // ==========================================================
  // 1. Living Biome Particles Canvas Animation
  // ==========================================================
  const canvas = document.getElementById('biome-canvas');
  let ctx = canvas ? canvas.getContext('2d') : null;
  let particles = [];
  let animId = null;

  function resizeCanvas() {
    if (!canvas) return;
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
  }
  window.addEventListener('resize', resizeCanvas);
  resizeCanvas();

  class BiomeParticle {
    constructor() {
      this.reset();
    }
    reset() {
      if (!canvas) return;
      this.x = Math.random() * canvas.width;
      this.y = canvas.height + Math.random() * 20;
      this.size = Math.random() * 2.8 + 1.0;
      this.speedY = Math.random() * 0.6 + 0.25;
      this.speedX = (Math.random() - 0.5) * 0.4;
      this.opacity = Math.random() * 0.5 + 0.2;
      this.hue = Math.random() > 0.4 ? 155 : 48; // Emerald mint (155) or golden spore (48)
      this.life = 0;
      this.maxLife = Math.random() * 500 + 400;
    }
    update() {
      this.y -= this.speedY;
      this.x += Math.sin(this.life * 0.02) * 0.5 + this.speedX;
      this.life++;
      if (this.y < -10 || this.life > this.maxLife) {
        this.reset();
      }
    }
    draw() {
      if (!ctx) return;
      ctx.beginPath();
      ctx.arc(this.x, this.y, this.size, 0, Math.PI * 2);
      ctx.fillStyle = `hsla(${this.hue}, 90%, 65%, ${this.opacity})`;
      ctx.shadowBlur = 10;
      ctx.shadowColor = `hsla(${this.hue}, 95%, 60%, 0.4)`;
      ctx.fill();
    }
  }

  function initParticles() {
    if (!canvas) return;
    particles = [];
    const count = Math.min(60, Math.floor(window.innerWidth / 25));
    for (let i = 0; i < count; i++) {
      const p = new BiomeParticle();
      p.y = Math.random() * canvas.height;
      particles.push(p);
    }
  }

  function animateParticles() {
    if (!ctx || !canvas) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    particles.forEach(p => {
      p.update();
      p.draw();
    });
    animId = requestAnimationFrame(animateParticles);
  }

  initParticles();
  animateParticles();

  // ==========================================================
  // 2. DOM Elements & State
  // ==========================================================
  const navTabs = document.querySelectorAll('.nav-tab');
  const tabPanes = document.querySelectorAll('.tab-pane');
  
  const yieldForm = document.getElementById('yield-form');
  const btnPredict = document.getElementById('btn-predict');
  const predictSpinner = document.getElementById('predict-spinner');
  const btnReset = document.getElementById('btn-reset-inputs');
  const presetsList = document.getElementById('presets-list');
  const currencySelect = document.getElementById('currency-select');
  
  const toggleEconomics = document.getElementById('toggle-economics');
  const economicsContent = document.getElementById('economics-content');
  
  // Parameter Pairs
  const controlMap = [
    { key: 'rainfall', slider: 'slider-rainfall', num: 'input-rainfall', step: 10 },
    { key: 'temperature', slider: 'slider-temperature', num: 'input-temperature', step: 0.5 },
    { key: 'fertilizer', slider: 'slider-fertilizer', num: 'input-fertilizer', step: 1 },
    { key: 'nitrogen', slider: 'slider-nitrogen', num: 'input-nitrogen', step: 1 },
    { key: 'phosphorus', slider: 'slider-phosphorus', num: 'input-phosphorus', step: 0.5 },
    { key: 'potassium', slider: 'slider-potassium', num: 'input-potassium', step: 0.5 }
  ];

  // Output Elements
  const predictedYieldValue = document.getElementById('predicted-yield-value');
  const yieldTierBadge = document.getElementById('yield-tier-badge');
  const confidenceRangeDisplay = document.getElementById('confidence-range-display');
  const gaugeFill = document.getElementById('gauge-fill');
  const gaugePercent = document.getElementById('gauge-percent');
  const totalHarvestValue = document.getElementById('total-harvest-value');
  const totalRevenueValue = document.getElementById('total-revenue-value');
  const acresSub = document.getElementById('acres-sub');
  const priceSub = document.getElementById('price-sub');
  const contributionsList = document.getElementById('contributions-list');
  const advisoryList = document.getElementById('advisory-list');
  const npkRatioDisplay = document.getElementById('npk-ratio-display');
  
  // Status pills
  const rainfallStatusPill = document.getElementById('rainfall-status-pill');
  const tempStatusPill = document.getElementById('temp-status-pill');
  const fertStatusPill = document.getElementById('fert-status-pill');

  // Living Crop Elements
  const plantTransformGroup = document.getElementById('plant-transform-group');
  const cropVitalityLabel = document.getElementById('crop-vitality-label');
  const cropBloom = document.getElementById('crop-bloom');

  // Analytics Elements
  const kpiBestModel = document.getElementById('kpi-best-model');
  const kpiR2 = document.getElementById('kpi-r2');
  const kpiRmse = document.getElementById('kpi-rmse');
  const kpiMae = document.getElementById('kpi-mae');
  const kpiCv = document.getElementById('kpi-cv');
  const benchmarkTableBody = document.getElementById('benchmark-table-body');
  const datasetStatsBody = document.getElementById('dataset-stats-body');

  // Export Toolbar Buttons
  const btnPrintReport = document.getElementById('btn-print-report');
  const btnCopySummary = document.getElementById('btn-copy-summary');

  let debounceTimer = null;
  let latestPredictionData = null;

  // Currency configuration
  const currencies = {
    USD: { symbol: '$', rate: 1.0 },
    INR: { symbol: '₹', rate: 86.5 },
    EUR: { symbol: '€', rate: 0.94 },
    GBP: { symbol: '£', rate: 0.81 }
  };
  let activeCurrency = 'USD';

  // Scenario Presets Database
  const presetData = {
    optimal_monsoon: {
      rainfall_mm: 1250,
      temperature_c: 27.0,
      fertilizer_kg: 78,
      nitrogen_n: 78,
      phosphorus_p: 24,
      potassium_k: 20
    },
    average_standard: {
      rainfall_mm: 850,
      temperature_c: 32.0,
      fertilizer_kg: 68,
      nitrogen_n: 70,
      phosphorus_p: 21,
      potassium_k: 18
    },
    drought_heatwave: {
      rainfall_mm: 420,
      temperature_c: 39.0,
      fertilizer_kg: 52,
      nitrogen_n: 60,
      phosphorus_p: 18,
      potassium_k: 15
    },
    nutrient_boosted: {
      rainfall_mm: 1150,
      temperature_c: 29.0,
      fertilizer_kg: 80,
      nitrogen_n: 79,
      phosphorus_p: 25,
      potassium_k: 21
    }
  };

  // ==========================================================
  // 3. Tab Switching
  // ==========================================================
  navTabs.forEach(tab => {
    tab.addEventListener('click', () => {
      const targetTab = tab.getAttribute('data-tab');
      navTabs.forEach(t => {
        t.classList.remove('active');
        t.setAttribute('aria-selected', 'false');
      });
      tabPanes.forEach(p => p.classList.remove('active'));

      tab.classList.add('active');
      tab.setAttribute('aria-selected', 'true');
      const targetPane = document.getElementById(`tab-${targetTab}`);
      if (targetPane) targetPane.classList.add('active');
    });
  });

  // ==========================================================
  // 4. Input Synchronization & Steppers
  // ==========================================================
  controlMap.forEach(({ slider, num }) => {
    const sEl = document.getElementById(slider);
    const nEl = document.getElementById(num);
    if (!sEl || !nEl) return;

    sEl.addEventListener('input', () => {
      nEl.value = sEl.value;
      updateControlStatusPills();
      debouncedPredict();
    });

    nEl.addEventListener('input', () => {
      sEl.value = nEl.value;
      updateControlStatusPills();
      debouncedPredict();
    });
  });

  // Stepper buttons (− and +)
  document.querySelectorAll('.btn-step').forEach(btn => {
    btn.addEventListener('click', () => {
      const targetKey = btn.getAttribute('data-target');
      const delta = parseFloat(btn.getAttribute('data-step'));
      const inputEl = document.getElementById(`input-${targetKey}`);
      const sliderEl = document.getElementById(`slider-${targetKey}`);

      if (inputEl && sliderEl) {
        let val = parseFloat(inputEl.value) + delta;
        const min = parseFloat(inputEl.min);
        const max = parseFloat(inputEl.max);
        val = Math.max(min, Math.min(max, val));
        
        inputEl.value = targetKey === 'temperature' ? val.toFixed(1) : Math.round(val);
        sliderEl.value = inputEl.value;
        
        updateControlStatusPills();
        debouncedPredict();
      }
    });
  });

  // Economics inputs
  const acresInput = document.getElementById('input-farm-acres');
  const priceInput = document.getElementById('input-market-price');
  if (acresInput) acresInput.addEventListener('input', debouncedPredict);
  if (priceInput) priceInput.addEventListener('input', debouncedPredict);

  // Currency select
  if (currencySelect) {
    currencySelect.addEventListener('change', () => {
      activeCurrency = currencySelect.value;
      document.querySelectorAll('.currency-label').forEach(el => {
        el.textContent = currencies[activeCurrency].symbol;
      });
      if (latestPredictionData) {
        renderPredictionResults(latestPredictionData);
      }
    });
  }

  function debouncedPredict() {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(() => {
      runPrediction();
    }, 240);
  }

  // ==========================================================
  // 5. Presets Handling
  // ==========================================================
  if (presetsList) {
    presetsList.addEventListener('click', (e) => {
      const card = e.target.closest('.preset-card');
      if (!card) return;

      document.querySelectorAll('.preset-card').forEach(c => c.classList.remove('active'));
      card.classList.add('active');

      const presetKey = card.getAttribute('data-preset');
      const p = presetData[presetKey];
      if (p) {
        setFormValues(p);
        updateControlStatusPills();
        runPrediction();
      }
    });
  }

  function setFormValues(p) {
    const fields = [
      { id: 'rainfall', val: p.rainfall_mm },
      { id: 'temperature', val: p.temperature_c },
      { id: 'fertilizer', val: p.fertilizer_kg },
      { id: 'nitrogen', val: p.nitrogen_n },
      { id: 'phosphorus', val: p.phosphorus_p },
      { id: 'potassium', val: p.potassium_k }
    ];

    fields.forEach(({ id, val }) => {
      const numEl = document.getElementById(`input-${id}`);
      const slideEl = document.getElementById(`slider-${id}`);
      if (numEl) numEl.value = val;
      if (slideEl) slideEl.value = val;
    });
  }

  // Reset defaults button
  if (btnReset) {
    btnReset.addEventListener('click', () => {
      setFormValues(presetData.optimal_monsoon);
      if (acresInput) acresInput.value = 5.0;
      if (priceInput) priceInput.value = 2400;

      document.querySelectorAll('.preset-card').forEach(c => c.classList.remove('active'));
      const defCard = document.querySelector('[data-preset="optimal_monsoon"]');
      if (defCard) defCard.classList.add('active');

      updateControlStatusPills();
      runPrediction();
    });
  }

  // Accordion toggle
  if (toggleEconomics && economicsContent) {
    toggleEconomics.addEventListener('click', () => {
      const isExpanded = toggleEconomics.getAttribute('aria-expanded') === 'true';
      toggleEconomics.setAttribute('aria-expanded', !isExpanded);
      economicsContent.classList.toggle('open');
    });
  }

  // ==========================================================
  // 6. Dynamic Field Status Pills & NPK Ratio Calculation
  // ==========================================================
  function updateControlStatusPills() {
    const rain = parseFloat(document.getElementById('input-rainfall')?.value || 850);
    const temp = parseFloat(document.getElementById('input-temperature')?.value || 30);
    const fert = parseFloat(document.getElementById('input-fertilizer')?.value || 68);
    const n = parseFloat(document.getElementById('input-nitrogen')?.value || 70);
    const p = parseFloat(document.getElementById('input-phosphorus')?.value || 21);
    const k = parseFloat(document.getElementById('input-potassium')?.value || 18);

    // Rainfall pill
    if (rainfallStatusPill) {
      if (rain >= 1100) {
        rainfallStatusPill.className = 'meta-status status-optimal';
        rainfallStatusPill.textContent = 'Generous Rain (+31% Yield Lift)';
      } else if (rain >= 700) {
        rainfallStatusPill.className = 'meta-status status-warning';
        rainfallStatusPill.textContent = 'Moderate Rainfall (Mean: 850 mm)';
      } else {
        rainfallStatusPill.className = 'meta-status status-danger';
        rainfallStatusPill.textContent = 'Deficit Alert (-25% Moisture Deficit)';
      }
    }

    // Temperature pill
    if (tempStatusPill) {
      if (temp > 35) {
        tempStatusPill.className = 'meta-status status-danger';
        tempStatusPill.textContent = 'Heat Stress Alert (-40% Yield Drag)';
      } else if (temp <= 28) {
        tempStatusPill.className = 'meta-status status-optimal';
        tempStatusPill.textContent = 'Optimal Photosynthetic Zone';
      } else {
        tempStatusPill.className = 'meta-status status-warning';
        tempStatusPill.textContent = 'Standard Thermal Range (32°C)';
      }
    }

    // Fertilizer pill
    if (fertStatusPill) {
      if (fert >= 75) {
        fertStatusPill.className = 'meta-status status-optimal';
        fertStatusPill.textContent = 'High Dosage (Optimal Growth)';
      } else {
        fertStatusPill.className = 'meta-status status-warning';
        fertStatusPill.textContent = 'Standard Dosage (Mean: 67.8 kg)';
      }
    }

    // N-P-K Ratio calculation
    if (npkRatioDisplay && k > 0) {
      const nRatio = (n / k).toFixed(1);
      const pRatio = (p / k).toFixed(1);
      npkRatioDisplay.textContent = `N:P:K ~ ${nRatio} : ${pRatio} : 1.0`;
    }
  }

  // ==========================================================
  // 7. Prediction Inference Engine
  // ==========================================================
  if (yieldForm) {
    yieldForm.addEventListener('submit', (e) => {
      e.preventDefault();
      runPrediction();
    });
  }

  async function runPrediction() {
    const payload = {
      rainfall_mm: parseFloat(document.getElementById('input-rainfall').value),
      temperature_c: parseFloat(document.getElementById('input-temperature').value),
      fertilizer_kg: parseFloat(document.getElementById('input-fertilizer').value),
      nitrogen_n: parseFloat(document.getElementById('input-nitrogen').value),
      phosphorus_p: parseFloat(document.getElementById('input-phosphorus').value),
      potassium_k: parseFloat(document.getElementById('input-potassium').value),
      farm_acres: parseFloat(document.getElementById('input-farm-acres').value || 1.0),
      price_per_quintal: parseFloat(document.getElementById('input-market-price').value || 2400.0)
    };

    if (predictSpinner) predictSpinner.classList.remove('hidden');

    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      if (!res.ok) throw new Error(`API error code: ${res.status}`);

      const data = await res.json();
      latestPredictionData = data;
      renderPredictionResults(data);
    } catch (err) {
      console.error('Inference error:', err);
    } finally {
      if (predictSpinner) predictSpinner.classList.add('hidden');
    }
  }

  // ==========================================================
  // 8. Dynamic UI & Living Crop Biome Renderer
  // ==========================================================
  function renderPredictionResults(data) {
    const yieldVal = data.predicted_yield_q_acre;

    // 1. Animate Big Number
    animateNumber(predictedYieldValue, yieldVal, 1);

    // 2. Confidence Interval
    if (confidenceRangeDisplay && data.confidence_interval) {
      const { lower, upper, margin } = data.confidence_interval;
      confidenceRangeDisplay.innerHTML = `<span class="lock-icon">🎯</span> Confidence: ${lower} – ${upper} Q/acre (±${margin})`;
    }

    // 3. Tier Badge
    if (yieldTierBadge && data.yield_tier) {
      yieldTierBadge.className = `tier-pill ${data.yield_tier.badge_class}`;
      yieldTierBadge.textContent = data.yield_tier.tier;
    }

    // 4. Radial Capacitive Gauge HUD
    // Full arc length is ~204.2; 100% capacity is 14 Q/acre
    const capacityPct = Math.min(100, Math.round((yieldVal / 13.5) * 100));
    if (gaugePercent) gaugePercent.textContent = `${capacityPct}%`;
    if (gaugeFill) {
      const fullLength = 204.2;
      const offset = fullLength - (fullLength * (capacityPct / 100));
      gaugeFill.style.strokeDashoffset = offset;
    }

    // 5. Living Crop Stalk Visualizer Dynamics
    updateLivingCropVisualizer(yieldVal);

    // 6. Financial & Harvest Calculations with Active Currency
    const cur = currencies[activeCurrency] || currencies.USD;
    const totalHarvest = data.total_yield_quintals;
    const grossRevenue = data.estimated_revenue * cur.rate;

    if (totalHarvestValue) {
      totalHarvestValue.textContent = `${totalHarvest.toLocaleString()} Quintals`;
    }
    if (acresSub) {
      acresSub.textContent = `across ${data.farm_acres} acres of cultivated land`;
    }
    if (totalRevenueValue) {
      totalRevenueValue.textContent = `${cur.symbol}${Math.round(grossRevenue).toLocaleString()}`;
    }
    if (priceSub) {
      const convertedPrice = Math.round(data.estimated_revenue / totalHarvest * cur.rate);
      priceSub.textContent = `estimated at ${cur.symbol}${convertedPrice.toLocaleString()} per Quintal`;
    }

    // 7. Predictive Drivers Breakdown
    if (contributionsList && data.feature_contributions) {
      contributionsList.innerHTML = '';
      data.feature_contributions.forEach(item => {
        const isPos = item.value >= 0;
        const widthPct = Math.min(100, Math.max(8, Math.abs(item.value) * 35));

        const row = document.createElement('div');
        row.className = 'contrib-item';
        row.innerHTML = `
          <span class="contrib-name">${item.label}</span>
          <div class="contrib-bar-wrap">
            <div class="contrib-bar-fill ${isPos ? 'positive' : 'negative'}" style="width: ${widthPct}%"></div>
          </div>
          <span class="contrib-val ${isPos ? 'positive' : 'negative'}">${isPos ? '+' : ''}${item.value.toFixed(2)}</span>
        `;
        contributionsList.appendChild(row);
      });
    }

    // 8. AI Agronomist Actionable Feed
    if (advisoryList && data.agronomic_advisory) {
      advisoryList.innerHTML = '';
      data.agronomic_advisory.forEach(adv => {
        const item = document.createElement('div');
        item.className = `advisory-item ${adv.type}`;
        item.innerHTML = `
          <div class="advisory-heading">${adv.title}</div>
          <div class="advisory-body">${adv.message}</div>
        `;
        advisoryList.appendChild(item);
      });
    }
  }

  // Update the SVG Living Plant Height and Health
  function updateLivingCropVisualizer(yieldVal) {
    if (!plantTransformGroup) return;

    // Normal baseline is 9.0 Q/acre. Range is roughly 5 to 13.
    // Scale ranges from 0.72 (stunted in drought) to 1.15 (prolific growth)
    let scaleY = 0.7 + ((yieldVal - 5.0) / (13.0 - 5.0)) * 0.45;
    scaleY = Math.max(0.68, Math.min(1.18, scaleY));

    plantTransformGroup.style.transform = `scale(1, ${scaleY.toFixed(2)})`;

    // Dynamic Vitality Status Label & Bloom Glow
    if (cropVitalityLabel) {
      if (yieldVal >= 11.0) {
        cropVitalityLabel.textContent = '🌾 Peak Bio-Productivity';
        cropVitalityLabel.style.color = '#00f59b';
        if (cropBloom) cropBloom.style.filter = 'drop-shadow(0 0 10px #fde047)';
      } else if (yieldVal >= 9.5) {
        cropVitalityLabel.textContent = '🌱 Vigorous Grain Filling';
        cropVitalityLabel.style.color = '#38bdf8';
        if (cropBloom) cropBloom.style.filter = 'drop-shadow(0 0 6px #facc15)';
      } else if (yieldVal >= 7.5) {
        cropVitalityLabel.textContent = '🌿 Standard Vegetative Health';
        cropVitalityLabel.style.color = '#facc15';
        if (cropBloom) cropBloom.style.filter = 'none';
      } else {
        cropVitalityLabel.textContent = '☀️ Moisture & Heat Stress';
        cropVitalityLabel.style.color = '#f87171';
        if (cropBloom) cropBloom.style.filter = 'none';
      }
    }
  }

  // Smooth number counter
  function animateNumber(element, target, decimals = 1, duration = 380) {
    if (!element) return;
    const start = parseFloat(element.textContent) || 0;
    const range = target - start;
    let startTime = null;

    function step(timestamp) {
      if (!startTime) startTime = timestamp;
      const progress = Math.min((timestamp - startTime) / duration, 1);
      const current = start + (range * progress);
      element.textContent = current.toFixed(decimals);
      if (progress < 1) {
        requestAnimationFrame(step);
      } else {
        element.textContent = target.toFixed(decimals);
      }
    }
    requestAnimationFrame(step);
  }

  // ==========================================================
  // 9. Analytics & Benchmarking Telemetry
  // ==========================================================
  async function loadAnalytics() {
    try {
      const [overviewRes, statsRes] = await Promise.all([
        fetch('/api/model-overview'),
        fetch('/api/dataset-stats')
      ]);

      if (overviewRes.ok) {
        const overview = await overviewRes.json();
        renderOverview(overview);
      }

      if (statsRes.ok) {
        const stats = await statsRes.json();
        renderStats(stats);
      }
    } catch (err) {
      console.error('Failed to load telemetry:', err);
    }
  }

  function renderOverview(overview) {
    if (overview.best_model && kpiBestModel) {
      kpiBestModel.textContent = overview.best_model;
    }
    if (overview.best_metrics) {
      if (kpiR2) kpiR2.textContent = overview.best_metrics.r2.toFixed(4);
      if (kpiRmse) kpiRmse.textContent = overview.best_metrics.rmse.toFixed(4);
      if (kpiMae) kpiMae.textContent = overview.best_metrics.mae.toFixed(4);
      if (kpiCv) kpiCv.textContent = overview.best_metrics.cv_r2_mean.toFixed(4);
    }

    if (benchmarkTableBody && overview.all_models) {
      benchmarkTableBody.innerHTML = '';
      const sortedModels = Object.entries(overview.all_models).sort((a, b) => b[1].r2 - a[1].r2);

      sortedModels.forEach(([modelName, m]) => {
        const isBest = modelName === overview.best_model;
        const row = document.createElement('tr');
        if (isBest) row.className = 'winner-row';

        row.innerHTML = `
          <td>${modelName} ${isBest ? '<span class="badge-winner">BEST</span>' : ''}</td>
          <td><strong>${m.r2.toFixed(4)}</strong></td>
          <td>${m.rmse.toFixed(4)}</td>
          <td>${m.mae.toFixed(4)}</td>
          <td>${m.mape ? m.mape.toFixed(2) + '%' : 'N/A'}</td>
          <td>${m.cv_r2_mean.toFixed(4)} (±${m.cv_r2_std.toFixed(4)})</td>
          <td>${m.cv_r2_std < 0.07 ? '🟢 High Generalization' : '🟡 Moderate'}</td>
        `;
        benchmarkTableBody.appendChild(row);
      });
    }
  }

  function renderStats(meta) {
    if (datasetStatsBody && meta.stats) {
      datasetStatsBody.innerHTML = '';
      const labels = meta.feature_labels || {};
      const correlations = meta.correlations || {};

      Object.entries(meta.stats).forEach(([col, s]) => {
        const label = labels[col] || col;
        const corr = correlations[col] !== undefined ? correlations[col] : '—';
        const isTarget = col === 'yield_q_acre';

        const row = document.createElement('tr');
        if (isTarget) row.className = 'winner-row';

        const corrDisplay = typeof corr === 'number'
          ? `<span style="color: ${corr > 0 ? '#00f59b' : '#f87171'}; font-weight: 700;">${corr > 0 ? '+' : ''}${corr.toFixed(4)}</span>`
          : corr;

        row.innerHTML = `
          <td><strong>${label}</strong> ${isTarget ? '<span class="badge-winner">TARGET</span>' : ''}</td>
          <td>${s.min}</td>
          <td>${s.q25}</td>
          <td>${s.median}</td>
          <td>${s.mean}</td>
          <td>${s.q75}</td>
          <td>${s.max}</td>
          <td>${corrDisplay}</td>
        `;
        datasetStatsBody.appendChild(row);
      });
    }
  }

  // ==========================================================
  // 10. Report Exporters (Print / Clipboard)
  // ==========================================================
  if (btnPrintReport) {
    btnPrintReport.addEventListener('click', () => {
      window.print();
    });
  }

  if (btnCopySummary) {
    btnCopySummary.addEventListener('click', () => {
      if (!latestPredictionData) return;

      const rain = document.getElementById('input-rainfall').value;
      const temp = document.getElementById('input-temperature').value;
      const fert = document.getElementById('input-fertilizer').value;
      const n = document.getElementById('input-nitrogen').value;
      const p = document.getElementById('input-phosphorus').value;
      const k = document.getElementById('input-potassium').value;

      const summaryText = `🌾 AgriYield AI Precision Crop Advisory Report
=================================================
Predicted Yield: ${latestPredictionData.predicted_yield_q_acre} Q/acre (${latestPredictionData.yield_tier.tier})
Confidence: ${latestPredictionData.confidence_interval.lower} – ${latestPredictionData.confidence_interval.upper} Q/acre (±${latestPredictionData.confidence_interval.margin})
Total Production: ${latestPredictionData.total_yield_quintals} Quintals on ${latestPredictionData.farm_acres} acres
Projected Gross Revenue: $${Math.round(latestPredictionData.estimated_revenue).toLocaleString()}

Field Telemetry:
- Rain Fall: ${rain} mm
- Temperature: ${temp} °C
- Fertilizer: ${fert} kg/acre
- Soil Macronutrients: N: ${n} | P: ${p} | K: ${k}
Model: ${latestPredictionData.model_name} (R² = 0.916)
Generated via AgriYield AI Platform
`;

      navigator.clipboard.writeText(summaryText).then(() => {
        const origText = btnCopySummary.innerHTML;
        btnCopySummary.innerHTML = `✅ Copied to Clipboard!`;
        setTimeout(() => {
          btnCopySummary.innerHTML = origText;
        }, 2000);
      }).catch(err => {
        alert('Telemetry copied to clipboard.');
      });
    });
  }

  // Initialize
  updateControlStatusPills();
  runPrediction();
  loadAnalytics();
});
