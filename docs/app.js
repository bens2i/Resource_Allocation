/* Motor client-side 100% determinístico: janela de meses, Plotly, explicações e Simulador FIRE */
(() => {
  "use strict";

  const STATE = {
    data: null,
    originalDataSnapshot: null,
    activeTab: "tab-1",
    regime: "com_imoveis",
    monthsWindow: 240,
    assetScope: "TODOS",
    searchQuery: "",
    optIndex: "omega", // omega | sharpe | sortino | treynor | modigliani
    area2Port: "equilibrada",
    recipeAmount: 100000,
    customWeights: {},
    imovelCustomActive: false,
    area3Port: "equilibrada",
    mcInitialCapital: 100000,
    sortCol: "retorno_real_aa",
    sortAsc: false,
    fireRegime: "ciclo_vida",
  };

  const PORT_LABELS = {
    conservadora: "Conservadora (Vol-Alvo 2,5%)",
    equilibrada: "Equilibrada (Vol-Alvo 6,5%)",
    arrojada: "Arrojada (Vol-Alvo 12,5%)",
  };

  const PORT_DESCRIPTIONS = {
    conservadora: "Oscilação muito baixa (~2,5% a.a.) — proteção de capital com base no Tesouro Selic e IPCA+.",
    equilibrada: "Equilíbrio real (~6,5% a.a.) — mistura Renda Fixa soberana/IPCA + ETFs de ações globais e locais.",
    arrojada: "Crescimento de longo prazo (~12,5% a.a.) — foco em ETFs de ações (S&P 500 + Ibovespa) + IPCA+.",
  };

  const CLASS_COLORS = {
    RENDA_FIXA_CDI: "#059669",
    TESOURO_DIRETO: "#0284c7",
    IMOVEL: "#d97706",
    ETF_BRASIL: "#7c3aed",
    ETF_INTERNACIONAL: "#2563eb",
    FII: "#db2777",
    ACOES: "#dc2626",
    CAMBIO: "#475569",
  };

  const CLASS_ROLE = {
    RENDA_FIXA_CDI: "Renda Fixa / Proteção & Caixa",
    TESOURO_DIRETO: "Título Público / Estabilidade ou IPCA",
    IMOVEL: "Ativo Real / Renda de Aluguel",
    ETF_BRASIL: "Bolsa Brasileira Diversificada",
    ETF_INTERNACIONAL: "Crescimento Global & Dólar",
    FII: "Fundos Imobiliários / Renda",
    ACOES: "Ação Individual B3 / Crescimento",
    CAMBIO: "Proteção Cambial",
  };

  function getPlotlyConfig() {
    return { responsive: true, displayModeBar: window.innerWidth > 768 };
  }

  function adjustAxisForMobile(axis) {
    if (!axis) return axis;
    const next = {
      ...axis,
      tickfont: { ...(axis.tickfont || {}), size: 11 },
      automargin: true,
    };
    if (typeof axis.title === "string") {
      next.title = { text: axis.title, font: { size: 11 } };
    } else if (axis.title && typeof axis.title === "object") {
      next.title = { ...axis.title, font: { ...(axis.title.font || {}), size: 11 } };
    }
    return next;
  }

  function getResponsivePlotlyLayout(baseLayout) {
    if (window.innerWidth > 768) {
      return baseLayout;
    }

    const mobileLayout = {
      ...baseLayout,
      font: { ...(baseLayout.font || {}), size: 11 },
      margin: { l: 42, r: 12, t: 40, b: 70 },
      legend: {
        ...(baseLayout.legend || {}),
        orientation: "h",
        y: -0.25,
        x: 0,
        font: { size: 11 },
      },
    };

    if (typeof baseLayout.title === "string") {
      mobileLayout.title = { text: baseLayout.title, font: { size: 14 } };
    } else if (baseLayout.title && typeof baseLayout.title === "object") {
      mobileLayout.title = {
        ...baseLayout.title,
        font: { ...(baseLayout.title.font || {}), size: 14 },
      };
    }

    if (baseLayout.xaxis) mobileLayout.xaxis = adjustAxisForMobile(baseLayout.xaxis);
    if (baseLayout.yaxis) mobileLayout.yaxis = adjustAxisForMobile(baseLayout.yaxis);
    if (baseLayout.yaxis2) mobileLayout.yaxis2 = adjustAxisForMobile(baseLayout.yaxis2);

    return mobileLayout;
  }

  // Formatadores PT-BR
  const fmtPct = (v, dec = 2) =>
    `${(Number(v) * 100).toLocaleString("pt-BR", {
      minimumFractionDigits: dec,
      maximumFractionDigits: dec,
    })}%`;

  const fmtNum = (v, dec = 2) =>
    Number(v).toLocaleString("pt-BR", {
      minimumFractionDigits: dec,
      maximumFractionDigits: dec,
    });

  const fmtBRL = (v) =>
    Number(v).toLocaleString("pt-BR", {
      style: "currency",
      currency: "BRL",
      maximumFractionDigits: 0,
    });

  const fmtPriceBRL = (v) =>
    Number(v).toLocaleString("pt-BR", {
      style: "currency",
      currency: "BRL",
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    });

  const fmtDateBR = (isoStr) => {
    if (!isoStr || typeof isoStr !== "string") return "";
    const parts = isoStr.slice(0, 10).split("-");
    if (parts.length !== 3) return isoStr;
    return `${parts[2]}/${parts[1]}/${parts[0]}`;
  };

  const fmtWindowText = (m) => {
    const yrs = m / 12;
    const yrsText = Number.isInteger(yrs) ? `${yrs} ${yrs === 1 ? "ano" : "anos"}` : `${yrs.toFixed(1).replace(".", ",")} anos`;
    return `${m} meses (${yrsText})`;
  };

  // PRNG determinístico (Mulberry32) + Box-Muller
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function generateGaussianMatrix(nSim, nSteps, seed = 42) {
    const rng = mulberry32(seed);
    const total = nSim * nSteps;
    const out = new Float64Array(total);
    for (let i = 0; i < total; i += 2) {
      let u1 = rng();
      let u2 = rng();
      if (u1 < 1e-12) u1 = 1e-12;
      const r = Math.sqrt(-2.0 * Math.log(u1));
      const theta = 2.0 * Math.PI * u2;
      out[i] = r * Math.cos(theta);
      if (i + 1 < total) out[i + 1] = r * Math.sin(theta);
    }
    return out;
  }

  function percentileSorted(sortedArr, p) {
    const n = sortedArr.length;
    if (n === 0) return 0;
    const idx = (p / 100) * (n - 1);
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    if (lo === hi) return sortedArr[lo];
    return sortedArr[lo] + (sortedArr[hi] - sortedArr[lo]) * (idx - lo);
  }

  // ---------------------------------------------------------------------------
  // Recálculo Client-Side de Métricas por Janela de Meses (espelho exato de risk.py/returns.py)
  // ---------------------------------------------------------------------------
  function annualizeArr(arr) {
    if (!arr.length) return 0;
    let prod = 1.0;
    for (let i = 0; i < arr.length; i++) prod *= 1.0 + arr[i];
    if (prod <= 0) return -1.0;
    return Math.pow(prod, 12.0 / arr.length) - 1.0;
  }

  function netAnnual(rNomAa, ir) {
    if (rNomAa <= 0 || ir <= 0) return rNomAa;
    return rNomAa * (1.0 - ir);
  }

  function netMonthlySeries(arr, ir) {
    if (ir <= 0 || !arr.length) return arr.slice();
    const rNomAa = annualizeArr(arr);
    const rLiqAa = netAnnual(rNomAa, ir);
    if (rNomAa <= 0 || Math.abs(rNomAa - rLiqAa) < 1e-15) return arr.slice();
    const drag = Math.pow((1.0 + rNomAa) / (1.0 + rLiqAa), 1.0 / 12.0);
    return arr.map((r) => (1.0 + r) / drag - 1.0);
  }

  function stdSample(arr) {
    const n = arr.length;
    if (n < 2) return 0;
    let sum = 0;
    for (let i = 0; i < n; i++) sum += arr[i];
    const mean = sum / n;
    let sq = 0;
    for (let i = 0; i < n; i++) {
      const d = arr[i] - mean;
      sq += d * d;
    }
    return Math.sqrt(sq / (n - 1));
  }

  function computeOmegaArr(rArr, thrArr, maxCap = 10.0) {
    if (!rArr.length) return 0;
    let gains = 0;
    let losses = 0;
    for (let i = 0; i < rArr.length; i++) {
      const diff = rArr[i] - thrArr[i];
      if (diff > 0) gains += diff;
      else losses += -diff;
    }
    if (losses <= 1e-12) return gains > 1e-12 ? maxCap : 1.0;
    return Math.min(gains / losses, maxCap);
  }

  function computeBetaArr(rArr, bArr) {
    const n = rArr.length;
    if (n < 2 || n !== bArr.length) return 0;
    let mr = 0;
    let mb = 0;
    for (let i = 0; i < n; i++) {
      mr += rArr[i];
      mb += bArr[i];
    }
    mr /= n;
    mb /= n;
    let cov = 0;
    let varB = 0;
    for (let i = 0; i < n; i++) {
      const db = bArr[i] - mb;
      cov += (rArr[i] - mr) * db;
      varB += db * db;
    }
    if (varB <= 1e-12) return 0;
    return cov / varB;
  }

  function computeWindowAssetsMetrics(monthsWindow) {
    const sm = STATE.data.series_mensais;
    const baseAssets = STATE.data.ativos;
    const filteredBase =
      STATE.regime === "sem_imoveis"
        ? baseAssets.filter((a) => a.classe !== "IMOVEL")
        : baseAssets;

    if (!sm || !sm.datas || !sm.datas.length) {
      return filteredBase;
    }

    const totalLen = sm.datas.length;
    const win = Math.min(Math.max(12, monthsWindow), totalLen);
    const startIdx = totalLen - win;
    const cdiSliceAll = sm.cdi.slice(startIdx);
    const ipcaSliceAll = sm.ipca.slice(startIdx);
    const bovaRawAll = sm.ativos["BOVA11"] ? sm.ativos["BOVA11"].slice(startIdx) : null;

    const rows = filteredBase.map((base) => {
      const rawSeries = sm.ativos[base.id_ativo];
      if (!rawSeries) return base;

      const rNom = [];
      const cdiM = [];
      const ipcaM = [];
      const bovaAligned = [];
      const rForBeta = [];
      for (let i = 0; i < win; i++) {
        const val = rawSeries[startIdx + i];
        if (val !== null && val !== undefined && Number.isFinite(val)) {
          rNom.push(val);
          cdiM.push(cdiSliceAll[i]);
          ipcaM.push(ipcaSliceAll[i]);
          if (bovaRawAll && bovaRawAll[i] !== null && bovaRawAll[i] !== undefined && Number.isFinite(bovaRawAll[i])) {
            rForBeta.push(val);
            bovaAligned.push(bovaRawAll[i]);
          }
        }
      }
      if (rNom.length < 2) return base;

      const ir = Number(base.aliquota_ir ?? 0.15);
      const rLiq = netMonthlySeries(rNom, ir);
      const cdiLiqM = netMonthlySeries(cdiM, 0.15);

      const retNomAa = annualizeArr(rNom);
      const retLiqAa = netAnnual(retNomAa, ir);
      const ipcaAa = annualizeArr(ipcaM);
      const retRealAa = (1.0 + retLiqAa) / (1.0 + ipcaAa) - 1.0;

      const cdiAa = annualizeArr(cdiM);
      const cdiLiqAa = netAnnual(cdiAa, 0.15);

      const volAa = stdSample(rNom) * Math.sqrt(12.0);

      // Downside deviation vs CDI líquido mensal
      let ddSqSum = 0;
      for (let i = 0; i < rLiq.length; i++) {
        const diff = Math.min(rLiq[i] - cdiLiqM[i], 0.0);
        ddSqSum += diff * diff;
      }
      const downsideAa = Math.sqrt(ddSqSum / rLiq.length) * Math.sqrt(12.0);

      // Drawdown e tempo de recuperação
      let wealth = 1.0;
      let peak = 1.0;
      let maxDd = 0.0;
      let maxRun = 0;
      let curRun = 0;
      for (let i = 0; i < rNom.length; i++) {
        wealth *= 1.0 + rNom[i];
        if (wealth > peak) peak = wealth;
        const dd = wealth / peak - 1.0;
        if (dd < maxDd) maxDd = dd;
        if (wealth < peak - 1e-12) {
          curRun += 1;
          if (curRun > maxRun) maxRun = curRun;
        } else {
          curRun = 0;
        }
      }

      // VaR 95% e CVaR 95%
      const sorted = rNom.slice().sort((a, b) => a - b);
      const var95 = percentileSorted(sorted, 5);
      let tailSum = 0;
      let tailCount = 0;
      for (let i = 0; i < sorted.length; i++) {
        if (sorted[i] <= var95) {
          tailSum += sorted[i];
          tailCount += 1;
        }
      }
      const cvar95 = tailCount > 0 ? tailSum / tailCount : var95;

      // Risco inflacionário
      let belowIpca = 0;
      for (let i = 0; i < rLiq.length; i++) {
        if (rLiq[i] < ipcaM[i]) belowIpca += 1;
      }
      const riscoInfl = belowIpca / rLiq.length;

      const sharpe = volAa > 1e-12 ? (retLiqAa - cdiLiqAa) / volAa : 0.0;
      const sortino = downsideAa > 1e-12 ? (retLiqAa - cdiLiqAa) / downsideAa : 0.0;
      const omega = computeOmegaArr(rLiq, cdiLiqM);
      const beta = computeBetaArr(rForBeta, bovaAligned);
      const benchVolAa = bovaAligned.length >= 2 ? stdSample(bovaAligned) * Math.sqrt(12.0) : 0.0;
      const treynor = Math.abs(beta) >= 0.05 ? (retLiqAa - cdiLiqAa) / beta : 0.0;
      const modiglianiM2 = cdiLiqAa + sharpe * benchVolAa;

      return {
        ...base,
        meses_historico: rNom.length,
        retorno_nominal_aa: retNomAa,
        retorno_liquido_aa: retLiqAa,
        retorno_real_aa: retRealAa,
        volatilidade_aa: volAa,
        downside_deviation_aa: downsideAa,
        max_drawdown: maxDd,
        tempo_recuperacao_meses: maxRun,
        var_95_mensal: var95,
        cvar_95_mensal: cvar95,
        risco_inflacionario_pct: riscoInfl,
        omega_ratio: omega,
        sharpe_ratio: sharpe,
        sortino_ratio: sortino,
        beta_ibov: beta,
        treynor_ratio: treynor,
        modigliani_m2: modiglianiM2,
      };
    });

    // Normalização cross-asset do score_risco_0_100 para a janela selecionada
    const maxVol = Math.max(...rows.map((r) => r.volatilidade_aa), 0);
    const maxDd = Math.max(...rows.map((r) => Math.abs(r.max_drawdown)), 0);
    const maxNegCvar = Math.max(...rows.map((r) => Math.max(0, -r.cvar_95_mensal)), 0);

    rows.forEach((r) => {
      const volNorm = maxVol > 1e-12 ? r.volatilidade_aa / maxVol : 0;
      const ddNorm = maxDd > 1e-12 ? Math.abs(r.max_drawdown) / maxDd : 0;
      const cvarNorm = maxNegCvar > 1e-12 ? Math.max(0, -r.cvar_95_mensal) / maxNegCvar : 0;
      const iliqPen = Math.min(r.liquidez_dias / 180.0, 1.0);
      r.score_risco_0_100 = Math.min(
        100,
        Math.max(0, 100 * (0.4 * volNorm + 0.25 * ddNorm + 0.2 * cvarNorm + 0.15 * iliqPen))
      );
    });

    return rows;
  }

  // Regras exatas do Ciclo de Vida FIRE (Seção 5 do GEMINI.md)
  function fatorEtapa(idade) {
    if (idade < 35) return 0.75;
    if (idade <= 54) return 1.0;
    if (idade <= 69) return 0.8;
    if (idade <= 79) return 0.7;
    return 0.85;
  }

  function adicionalFilhos(idade, idadeAtual, qtdFilhos, idadeCacula) {
    if (qtdFilhos <= 0) return 0.0;
    const idadeCaculaNoAno = idadeCacula + (idade - idadeAtual);
    if (idadeCaculaNoAno >= 23) return 0.0;
    if (qtdFilhos === 1) return 0.25;
    if (qtdFilhos === 2) return 0.45;
    return 0.6;
  }

  function gastoMensalReal(gastoBase, idade, idadeAtual, qtdFilhos, idadeCacula, regime) {
    if (regime === "fixo") return gastoBase;
    return gastoBase * fatorEtapa(idade) * (1 + adicionalFilhos(idade, idadeAtual, qtdFilhos, idadeCacula));
  }

  async function loadDashboardData() {
    try {
      const resp = await fetch("./data.json", { cache: "no-store" });
      if (resp.ok) return await resp.json();
    } catch (_) {
      // Fallback para abertura direta via file://
    }
    if (window.__DASHBOARD_DATA__) return window.__DASHBOARD_DATA__;
    throw new Error(
      "Não foi possível carregar docs/data.json. Execute `python src/main.py` ou sirva a pasta docs/ via HTTP."
    );
  }

  function getActiveRegimeData() {
    return STATE.data.regimes[STATE.regime];
  }

  function getActiveOptBundle() {
    const reg = getActiveRegimeData();
    const map = reg.otimizacoes_por_indice || {};
    if (map[STATE.optIndex]) return map[STATE.optIndex];
    return {
      indice: "omega",
      titulo: "Índice Omega (Ω)",
      quando_usar: "Critério padrão: avalia toda a distribuição real de retornos (assimetria e caudas).",
      carteiras: reg.carteiras,
    };
  }

  function getActiveCarteiras() {
    return getActiveOptBundle().carteiras;
  }

  function formatSelectedIndexBadge(cart) {
    const idx = STATE.optIndex;
    if (idx === "sharpe") return `Sharpe ${fmtNum(cart.sharpe_ratio)}`;
    if (idx === "sortino") return `Sortino ${fmtNum(cart.sortino_ratio)}`;
    if (idx === "treynor") return `Treynor ${fmtNum(cart.treynor_ratio ?? 0)}`;
    if (idx === "modigliani") return `M² ${fmtPct(cart.modigliani_m2 ?? 0)}`;
    return `Omega (Ω) ${fmtNum(cart.omega_ratio ?? 1, 2)}`;
  }

  function updateRegimeBadges() {
    const label = STATE.regime === "com_imoveis" ? "Regime: Com Imóveis" : "Regime: Sem Imóveis";
    document.querySelectorAll("[data-regime-badge]").forEach((el) => {
      el.textContent = label;
    });
  }

  // ---------------------------------------------------------------------------
  // ÁREA 1: Panorama Macro e Ativos (com janela selecionável de meses)
  // ---------------------------------------------------------------------------
  function renderMacroCards() {
    const m = STATE.data.macro;
    const meta = STATE.data.metadata;
    const jAnos = meta.janela_anos || 20;
    document.getElementById("meta-subtitle").textContent =
      `Base histórica de até ${jAnos} anos (${fmtDateBR(meta.data_inicio_macro)} a ${fmtDateBR(meta.data_fim_macro)} • ${meta.meses_macro} meses) • Última atualização: ${fmtDateBR(meta.atualizado_em)}`;

    const selicAtual = m.selic_atual_aa ?? m.selic_12m;
    const cdiAtual = m.cdi_atual_aa ?? m.cdi_12m;
    const selicRef = m.selic_data_ref ? `Ref. ${fmtDateBR(m.selic_data_ref)}` : "Último pregão";
    const cdiRef = m.cdi_data_ref ? `Ref. ${fmtDateBR(m.cdi_data_ref)}` : "Último pregão";
    const ptaxRef = m.ptax_data_ref ? `Ref. ${fmtDateBR(m.ptax_data_ref)}` : "Último pregão";

    const cards = [
      { label: "IPCA (12m)", val: fmtPct(m.ipca_12m), sub: `Média ${jAnos}a: ${fmtPct(m.ipca_aa)} a.a.` },
      { label: "IGP-M (12m)", val: fmtPct(m.igpm_12m), sub: `Média ${jAnos}a: ${fmtPct(m.igpm_aa)} a.a.` },
      {
        label: "Selic Over Atual (a.a.)",
        val: fmtPct(selicAtual),
        sub: `${selicRef} • Acum. 12m: ${fmtPct(m.selic_12m)}`,
      },
      {
        label: "CDI Atual (a.a.)",
        val: fmtPct(cdiAtual),
        sub: `${cdiRef} • Acum. 12m: ${fmtPct(m.cdi_12m)}`,
      },
      {
        label: "Dólar PTAX (Venda)",
        val: `R$ ${fmtNum(m.ptax_atual, 2)}`,
        sub: `${ptaxRef} • Var. 12m: ${m.ptax_var_12m >= 0 ? "+" : ""}${fmtPct(m.ptax_var_12m)}`,
      },
      {
        label: "Juros Reais Atuais (a.a.)",
        val: fmtPct(m.juros_reais_12m),
        sub: "Selic atual descontada do IPCA 12m",
        cls: "kpi-accent",
      },
    ];

    document.getElementById("macro-cards").innerHTML = cards
      .map(
        (c) => `
        <div class="kpi-card ${c.cls || ""}">
          <div class="kpi-label">${c.label}</div>
          <div class="kpi-value">${c.val}</div>
          <div class="kpi-sub">${c.sub}</div>
        </div>`
      )
      .join("");
  }

  // ---------------------------------------------------------------------------
  // Recálculo Client-Side das Premissas do Imóvel (Área 1 + Otimizador Área 2 + FIRE)
  // ---------------------------------------------------------------------------
  function solveTargetVolJS(muAnn, covAnn, targetVol, privIdx, privCap, maxSingle) {
    const n = muAnn.length;
    const cap = Math.max(maxSingle, 1 / n + 1e-6);

    function projectConstraints(wIn) {
      const w = wIn.slice();
      for (let iter = 0; iter < 12; iter++) {
        for (let i = 0; i < n; i++) w[i] = Math.min(cap, Math.max(0, w[i]));
        let privSum = 0;
        for (let k = 0; k < privIdx.length; k++) privSum += w[privIdx[k]];
        if (privSum > privCap && privSum > 1e-12) {
          const ratio = privCap / privSum;
          for (let k = 0; k < privIdx.length; k++) w[privIdx[k]] *= ratio;
        }
        let s = 0;
        for (let i = 0; i < n; i++) s += w[i];
        if (s <= 1e-12) {
          for (let i = 0; i < n; i++) w[i] = 1 / n;
        } else {
          // Redistribui excesso/falta preferencialmente fora do crédito privado se no teto
          const diff = 1.0 - s;
          const free = [];
          for (let i = 0; i < n; i++) {
            const isPriv = privIdx.includes(i);
            if (diff > 0) {
              if (w[i] < cap - 1e-9 && (!isPriv || privSum < privCap - 1e-9)) free.push(i);
            } else {
              if (w[i] > 1e-9) free.push(i);
            }
          }
          if (free.length > 0) {
            const delta = diff / free.length;
            for (let k = 0; k < free.length; k++) w[free[k]] += delta;
          } else {
            for (let i = 0; i < n; i++) w[i] /= s;
          }
        }
      }
      let s = 0;
      for (let i = 0; i < n; i++) {
        if (w[i] < 1e-5) w[i] = 0;
        s += w[i];
      }
      for (let i = 0; i < n; i++) w[i] = s > 0 ? w[i] / s : 1 / n;
      return w;
    }

    function portStats(w) {
      let r = 0;
      for (let i = 0; i < n; i++) r += w[i] * muAnn[i];
      let v2 = 0;
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) v2 += w[i] * covAnn[i][j] * w[j];
      }
      return { ret: r, vol: Math.sqrt(Math.max(v2, 0)) };
    }

    // 1. Encontra âncora de baixa volatilidade (minimiza variância sujeito ao teto)
    let wMin = projectConstraints(new Array(n).fill(1 / n));
    for (let step = 0; step < 180; step++) {
      const grad = new Array(n).fill(0);
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) grad[i] += 2 * covAnn[i][j] * wMin[j];
      }
      const lr = 0.25 / (1 + step * 0.03);
      wMin = projectConstraints(wMin.map((wi, i) => wi - lr * grad[i]));
    }

    // 2. Ascensão penalizada para maximizar retorno sujeito a vol <= targetVol
    let bestW = wMin.slice();
    let bestRet = portStats(wMin).ret;
    const lambdas = [0.2, 0.6, 1.5, 4.0, 12.0, 35.0, 100.0];

    for (let li = 0; li < lambdas.length; li++) {
      const lam = lambdas[li];
      let w = wMin.slice();
      for (let step = 0; step < 260; step++) {
        const grad = new Array(n).fill(0);
        for (let i = 0; i < n; i++) {
          let covWi = 0;
          for (let j = 0; j < n; j++) covWi += covAnn[i][j] * w[j];
          grad[i] = muAnn[i] - lam * covWi;
        }
        const lr = 0.35 / (1 + step * 0.025);
        w = projectConstraints(w.map((wi, i) => wi + lr * grad[i]));
      }
      const st = portStats(w);
      if (st.vol <= targetVol + 0.0015) {
        if (st.ret > bestRet) {
          bestRet = st.ret;
          bestW = w.slice();
        }
      } else {
        // Interpolação binária entre wMin e w para bater exatamente na borda targetVol
        let lo = 0;
        let hi = 1;
        for (let b = 0; b < 18; b++) {
          const mid = 0.5 * (lo + hi);
          const wm = wMin.map((v, i) => (1 - mid) * v + mid * w[i]);
          if (portStats(wm).vol <= targetVol) lo = mid;
          else hi = mid;
        }
        const wEdge = projectConstraints(wMin.map((v, i) => (1 - lo) * v + lo * w[i]));
        const stEdge = portStats(wEdge);
        if (stEdge.vol <= targetVol + 0.002 && stEdge.ret > bestRet) {
          bestRet = stEdge.ret;
          bestW = wEdge;
        }
      }
    }
    return bestW;
  }

  function applyImovelInputsClientSide(isReset = false) {
    const def = STATE.originalDataSnapshot.imovel_defaults || {
      id_ativo: "IMOVEL_RESIDENCIAL",
      yield_aluguel_anual: 0.055,
      valorizacao_anual_estimada: 0.04,
      vacancia_ou_custos_anual: 0.015,
      volatilidade_estimada: 0.08,
      aliquota_ir: 0.15,
    };
    const imId = def.id_ativo || "IMOVEL_RESIDENCIAL";

    if (isReset) {
      document.getElementById("imovel-yield").value = (def.yield_aluguel_anual * 100).toFixed(1);
      document.getElementById("imovel-valorizacao").value = (def.valorizacao_anual_estimada * 100).toFixed(1);
      document.getElementById("imovel-vacancia").value = (def.vacancia_ou_custos_anual * 100).toFixed(1);
      document.getElementById("imovel-ir").value = (def.aliquota_ir * 100).toFixed(1);
      document.getElementById("imovel-vol").value = (def.volatilidade_estimada * 100).toFixed(1);
      STATE.data = JSON.parse(JSON.stringify(STATE.originalDataSnapshot));
      STATE.imovelCustomActive = false;
      updateImovelSummaryBanner();
      renderAllAreas();
      return;
    }

    const yieldAa = Math.max(0, (parseFloat(document.getElementById("imovel-yield").value) || 0) / 100);
    const valAa = (parseFloat(document.getElementById("imovel-valorizacao").value) || 0) / 100;
    const vacAa = Math.max(0, (parseFloat(document.getElementById("imovel-vacancia").value) || 0) / 100);
    const irRate = Math.min(1, Math.max(0, (parseFloat(document.getElementById("imovel-ir").value) || 0) / 100));
    const volAa = Math.max(0.005, (parseFloat(document.getElementById("imovel-vol").value) || 8) / 100);

    // Parte sempre do snapshot original para evitar acúmulo de arredondamento
    STATE.data = JSON.parse(JSON.stringify(STATE.originalDataSnapshot));
    STATE.imovelCustomActive = true;

    const sm = STATE.data.series_mensais;
    const origSeries = STATE.originalDataSnapshot.series_mensais.ativos[imId];
    if (!origSeries || !origSeries.length) return;

    // Preserva exatamente o perfil de ruído padronizado original e reescala para a nova média e vol
    const origMean = origSeries.reduce((a, b) => a + b, 0) / origSeries.length;
    const origStd = stdSample(origSeries) || 1e-6;
    const rAnualNom = yieldAa + valAa - vacAa;
    const rMensalAlvo = Math.pow(Math.max(1 + rAnualNom, 0.05), 1 / 12) - 1;
    const stdMensalAlvo = volAa / Math.sqrt(12);

    const newNomSeries = origSeries.map((v) => {
      const z = (v - origMean) / origStd;
      return Math.max(-0.95, rMensalAlvo + z * stdMensalAlvo);
    });
    sm.ativos[imId] = newNomSeries;

    // Atualiza metadados do imóvel em STATE.data.ativos
    const imRec = STATE.data.ativos.find((a) => a.id_ativo === imId);
    if (imRec) {
      imRec.aliquota_ir = irRate;
      const recalculated = computeWindowAssetsMetrics(sm.datas.length).find((a) => a.id_ativo === imId);
      if (recalculated) Object.assign(imRec, recalculated);
    }

    // Recalcula mu_mensal, cov_mensal e os 3 perfis de Volatilidade-Alvo para o regime com_imoveis
    const reg = STATE.data.regimes.com_imoveis;
    const elig = reg.ativos_elegiveis;
    const imIdx = elig.indexOf(imId);
    if (imIdx >= 0) {
      const netIm = netMonthlySeries(newNomSeries, irRate);
      const realIm = netIm.map((r, t) => (1 + r) / (1 + sm.ipca[t]) - 1);
      const muImM = realIm.reduce((a, b) => a + b, 0) / realIm.length;
      const stdImM = stdSample(realIm);
      const origStdImM = Math.sqrt(Math.max(reg.cov_mensal[imIdx][imIdx], 1e-12));
      const scaleVol = origStdImM > 1e-12 ? stdImM / origStdImM : 1.0;

      reg.mu_mensal_map[imId] = muImM;
      for (let j = 0; j < elig.length; j++) {
        if (j === imIdx) {
          reg.cov_mensal[imIdx][imIdx] = stdImM * stdImM;
        } else {
          reg.cov_mensal[imIdx][j] *= scaleVol;
          reg.cov_mensal[j][imIdx] = reg.cov_mensal[imIdx][j];
        }
      }

      const muAnn = elig.map((id) => Math.pow(1 + reg.mu_mensal_map[id], 12) - 1);
      const covAnn = reg.cov_mensal.map((row) => row.map((v) => v * 12));
      const assetsById = {};
      STATE.data.ativos.forEach((a) => (assetsById[a.id_ativo] = a));
      const privIdx = [];
      elig.forEach((id, i) => {
        if (assetsById[id]?.classe === "RENDA_FIXA_CDI") privIdx.push(i);
      });

      const profiles = [
        { key: "conservadora", targetVol: 0.025, maxSingle: 0.65 },
        { key: "equilibrada", targetVol: 0.065, maxSingle: 0.45 },
        { key: "arrojada", targetVol: 0.125, maxSingle: 0.65 },
      ];

      profiles.forEach(({ key, targetVol, maxSingle }) => {
        const w = solveTargetVolJS(muAnn, covAnn, targetVol, privIdx, reg.teto_credito_privado || 0.2, maxSingle);
        let muP = 0;
        for (let i = 0; i < elig.length; i++) muP += w[i] * reg.mu_mensal_map[elig[i]];
        let varM = 0;
        for (let i = 0; i < elig.length; i++) {
          for (let j = 0; j < elig.length; j++) varM += w[i] * reg.cov_mensal[i][j] * w[j];
        }
        const volM = Math.sqrt(Math.max(varM, 0));
        const volA = volM * Math.sqrt(12);
        const retA = Math.pow(1 + muP, 12) - 1;
        const sharpe = volA > 1e-12 ? (retA - reg.rf_real_aa) / volA : 0;

        const pesosMap = {};
        const mcrMap = {};
        const pcrMap = {};
        elig.forEach((id, i) => {
          pesosMap[id] = w[i];
          let covWi = 0;
          for (let j = 0; j < elig.length; j++) covWi += covAnn[i][j] * w[j];
          const mcr = volA > 1e-12 ? covWi / volA : 0;
          mcrMap[id] = mcr;
          pcrMap[id] = volA > 1e-12 ? (w[i] * mcr) / volA : 0;
        });

        Object.assign(reg.carteiras[key], {
          pesos: pesosMap,
          retorno_real_aa: retA,
          volatilidade_aa: volA,
          sharpe_ratio: sharpe,
          mu_mensal_real: muP,
          vol_mensal_real: volM,
          contribuicao_marginal_risco: mcrMap,
          contribuicao_percentual_risco: pcrMap,
        });
      });
    }

    // Atualiza também os bundles de otimização em com_imoveis quando o usuário edita o imóvel
    if (reg.otimizacoes_por_indice) {
      Object.keys(reg.otimizacoes_por_indice).forEach((k) => {
        reg.otimizacoes_por_indice[k].carteiras = reg.carteiras;
      });
    }

    updateImovelSummaryBanner();
    renderAllAreas();
  }

  function updateImovelSummaryBanner() {
    const card = document.getElementById("imovel-editor-card");
    if (!card) return;
    card.classList.toggle("hidden", STATE.regime !== "com_imoveis");
    if (STATE.regime !== "com_imoveis") return;

    const imRec = STATE.data.ativos.find((a) => a.classe === "IMOVEL");
    const summaryEl = document.getElementById("imovel-live-summary");
    if (!imRec || !summaryEl) return;
    const eqW = (STATE.data.regimes.com_imoveis.carteiras.equilibrada.pesos[imRec.id_ativo] || 0) * 100;
    const arrW = (STATE.data.regimes.com_imoveis.carteiras.arrojada.pesos[imRec.id_ativo] || 0) * 100;
    summaryEl.innerHTML =
      `<strong>Imóvel simulado agora:</strong> Retorno Nominal <strong>${fmtPct(imRec.retorno_nominal_aa)} a.a.</strong> • ` +
      `Líquido de IR <strong>${fmtPct(imRec.retorno_liquido_aa)} a.a.</strong> • ` +
      `Real acima do IPCA <strong>${fmtPct(imRec.retorno_real_aa)} a.a.</strong> • Volatilidade <strong>${fmtPct(imRec.volatilidade_aa)}</strong> → ` +
      `Peso ótimo sugerido: <strong>${fmtNum(eqW, 1)}%</strong> na Equilibrada e <strong>${fmtNum(arrW, 1)}%</strong> na Arrojada.`;
  }

  function renderArea1() {
    const win = STATE.monthsWindow;
    const winLabel = fmtWindowText(win);
    const sm = STATE.data.series_mensais;
    let rangeStr = "";
    if (sm && sm.datas && sm.datas.length >= win) {
      const startD = sm.datas[sm.datas.length - win];
      const endD = sm.datas[sm.datas.length - 1];
      rangeStr = ` (${fmtDateBR(startD)} a ${fmtDateBR(endD)})`;
    }

    document.getElementById("months-window-label").textContent = winLabel;
    document.getElementById("scatter-title").textContent =
      `Dispersão: Risco (Volatilidade a.a.) × Retorno Real Líquido a.a. — Período de ${winLabel}`;
    document.getElementById("scatter-subtitle").textContent =
      `Métricas calculadas sobre os últimos ${winLabel}${rangeStr}, descontando IR efetivo e inflação (IPCA, Equação de Fisher).`;
    document.getElementById("table-title").textContent =
      `Tabela Comparativa de Métricas Intrínsecas e Complementares — Últimos ${winLabel}`;

    const allAssets = computeWindowAssetsMetrics(win);
    const scatterAssets = allAssets;

    // Nota metodológica compacta do IMAB11 (com link para o Guia Educacional)
    const imabAsset = STATE.data.ativos.find((a) => a.id_ativo === "IMAB11");
    const imabNoteEl = document.getElementById("imab-method-note");
    if (imabAsset && imabAsset.nota_metodologica && imabNoteEl) {
      imabNoteEl.innerHTML =
        `* <strong>IMAB11:</strong> histórico pré-IPO (2006–2019) completado com proxy IMA-B de NTN-Bs reais do Tesouro Transparente. ` +
        `<a href="educacional.html#metricas" class="inline-edu-link">Saiba mais →</a>`;
    }

    // Scatter Risco x Retorno Real Líquido agrupado por classe
    const byClass = {};
    scatterAssets.forEach((a) => {
      if (!byClass[a.classe]) byClass[a.classe] = [];
      byClass[a.classe].push(a);
    });

    const traces = Object.entries(byClass).map(([classe, items]) => ({
      type: "scatter",
      mode: "markers+text",
      name: classe.replace(/_/g, " "),
      x: items.map((a) => a.volatilidade_aa * 100),
      y: items.map((a) => a.retorno_real_aa * 100),
      text: items.map((a) => a.id_ativo),
      textposition: "top center",
      textfont: { size: 10, color: "#334155" },
      marker: {
        size: items.map((a) => 11 + a.score_risco_0_100 * 0.24),
        color: CLASS_COLORS[classe] || "#2563eb",
        opacity: 0.88,
        line: { width: 1.5, color: "#ffffff" },
      },
      customdata: items.map((a) => [
        a.nome,
        a.meses_historico,
        fmtPct(a.retorno_liquido_aa),
        fmtPct(a.max_drawdown),
        fmtNum(a.sharpe_ratio),
        fmtNum(a.score_risco_0_100, 1),
      ]),
      hovertemplate:
        "<b>%{customdata[0]}</b> (%{customdata[1]} meses)<br>" +
        "Volatilidade a.a.: %{x:.2f}%<br>" +
        "Retorno Real Líq. a.a.: %{y:.2f}%<br>" +
        "Retorno Líquido a.a.: %{customdata[2]}<br>" +
        "Max Drawdown: %{customdata[3]}<br>" +
        "Sharpe: %{customdata[4]} | Score Risco: %{customdata[5]}<extra></extra>",
    }));

    Plotly.newPlot(
      "chart-scatter",
      traces,
      getResponsivePlotlyLayout({
        margin: { l: 58, r: 24, t: 18, b: 54 },
        xaxis: { title: `Volatilidade Anualizada (%) — janela ${win}m`, gridcolor: "#e2e8f0", zeroline: true },
        yaxis: { title: `Retorno Real Líquido a.a. (%) — janela ${win}m`, gridcolor: "#e2e8f0", zeroline: true },
        legend: { orientation: "h", y: -0.24 },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
      }),
      getPlotlyConfig()
    );

    renderAssetsTable(allAssets);
  }

  function renderAssetsTable(assetsInput) {
    const baseList = [...(assetsInput || computeWindowAssetsMetrics(STATE.monthsWindow))];
    const q = (STATE.searchQuery || "").trim().toLowerCase();

    let assets = baseList;
    if (STATE.assetScope === "TESOURO_DIRETO") {
      assets = assets.filter((a) => a.classe === "TESOURO_DIRETO");
    } else if (STATE.assetScope === "ETFS") {
      assets = assets.filter((a) => a.classe === "ETF_BRASIL" || a.classe === "ETF_INTERNACIONAL");
    } else if (STATE.assetScope === "RF_IMOVEL") {
      assets = assets.filter(
        (a) => a.classe === "RENDA_FIXA_CDI" || a.classe === "FII" || a.classe === "IMOVEL"
      );
    }

    const statusEl = document.getElementById("asset-search-status");
    if (q.length > 0) {
      assets = baseList.filter(
        (a) =>
          a.id_ativo.toLowerCase().includes(q) ||
          a.nome.toLowerCase().includes(q) ||
          a.classe.toLowerCase().includes(q) ||
          (a.taxa_hoje || "").toLowerCase().includes(q)
      );
      statusEl.textContent = `Busca ativa: ${assets.length} bloco(s) encontrado(s).`;
    } else {
      statusEl.textContent = `Exibindo ${assets.length} de ${baseList.length} grandes blocos.`;
    }

    const col = STATE.sortCol;
    const asc = STATE.sortAsc ? 1 : -1;

    assets.sort((a, b) => {
      const va = a[col];
      const vb = b[col];
      if (typeof va === "string" || typeof vb === "string") {
        return String(va || "").localeCompare(String(vb || ""), "pt-BR") * asc;
      }
      const na = va === null || va === undefined ? -1 : Number(va);
      const nb = vb === null || vb === undefined ? -1 : Number(vb);
      return (na - nb) * asc;
    });

    document.querySelectorAll("#assets-table thead th").forEach((th) => {
      th.classList.remove("sorted-asc", "sorted-desc");
      if (th.dataset.sort === col) {
        th.classList.add(STATE.sortAsc ? "sorted-asc" : "sorted-desc");
      }
    });

    const tbody = document.getElementById("assets-tbody");
    if (!assets.length) {
      tbody.innerHTML = `<tr><td colspan="20" style="text-align:center;padding:18px;color:#64748b">Nenhum ativo encontrado para "${STATE.searchQuery}".</td></tr>`;
      return;
    }
    tbody.innerHTML = assets
      .map((a) => {
        const riskCls =
          a.score_risco_0_100 < 30 ? "risk-low" : a.score_risco_0_100 < 60 ? "risk-med" : "risk-high";
        const realCls = a.retorno_real_aa >= 0 ? "val-pos" : "val-neg";
        const om = Number(a.omega_ratio ?? 1.0);
        const omCls = om >= 1.25 ? "omega-good" : om >= 1.0 ? "omega-mid" : "omega-low";
        const extraSub = a.taxa_hoje
          ? `${a.id_ativo} • <span style="color:#059669;font-weight:600">Hoje: ${a.taxa_hoje}</span>`
          : a.id_ativo === "IMAB11" && a.nota_metodologica
            ? `${a.id_ativo} • <span style="color:#1d4ed8">Proxy IMA-B pré-IPO*</span>`
            : a.id_ativo;
        const cotacaoCell =
          a.cotacao_atual !== null && a.cotacao_atual !== undefined
            ? `<strong>${fmtPriceBRL(a.cotacao_atual)}</strong>${a.cotacao_data_ref ? `<br><small style="color:#64748b">${fmtDateBR(a.cotacao_data_ref)}</small>` : ""}`
            : a.taxa_hoje
              ? `<span style="color:#059669;font-weight:600">${a.taxa_hoje}</span>`
              : `<span style="color:#94a3b8">Manual</span>`;
        return `
          <tr>
            <td><strong>${a.nome}</strong><br><small style="color:#64748b">${extraSub}</small></td>
            <td><span class="class-pill">${a.classe}</span></td>
            <td class="num">${cotacaoCell}</td>
            <td class="num">${a.meses_historico}</td>
            <td class="num">${fmtPct(a.retorno_nominal_aa)}</td>
            <td class="num">${fmtPct(a.retorno_liquido_aa)}</td>
            <td class="num ${realCls}">${fmtPct(a.retorno_real_aa)}</td>
            <td class="num">${fmtPct(a.volatilidade_aa)}</td>
            <td class="num val-neg">${fmtPct(a.max_drawdown)}</td>
            <td class="num">${a.tempo_recuperacao_meses}</td>
            <td class="num">${fmtPct(a.var_95_mensal)}</td>
            <td class="num">${fmtPct(a.cvar_95_mensal)}</td>
            <td class="num">${fmtPct(a.risco_inflacionario_pct, 1)}</td>
            <td class="num"><span class="omega-pill ${omCls}">${fmtNum(om, 2)}</span></td>
            <td class="num">${fmtNum(a.sharpe_ratio)}</td>
            <td class="num">${fmtNum(a.sortino_ratio)}</td>
            <td class="num">${fmtNum(a.treynor_ratio ?? 0)}</td>
            <td class="num">${fmtPct(a.modigliani_m2 ?? 0)}</td>
            <td class="num">${a.liquidez_dias}</td>
            <td class="num"><span class="risk-pill ${riskCls}">${fmtNum(a.score_risco_0_100, 1)}</span></td>
          </tr>`;
      })
      .join("");
  }

  // ---------------------------------------------------------------------------
  // Construtor Interativo "Monte Seu Portfólio" (Client-Side)
  // ---------------------------------------------------------------------------
  function initDefaultCustomWeights() {
    const reg = getActiveRegimeData();
    const elig = reg.ativos_elegiveis;
    const starter = {
      TESOURO_SELIC: 25,
      LCI_IPCA_MAIS: 25,
      IVVB11: 20,
      BOVA11: 15,
      XFIX11: 15,
    };
    const weights = {};
    elig.forEach((id) => {
      weights[id] = starter[id] || 0;
    });
    const sum = Object.values(weights).reduce((a, b) => a + b, 0);
    if (sum <= 0 && elig.length > 0) {
      const eq = Math.round(100 / elig.length);
      elig.forEach((id) => (weights[id] = eq));
    }
    STATE.customWeights = weights;
  }

  function ensureCustomWeightsForRegime() {
    const elig = getActiveRegimeData().ativos_elegiveis;
    if (!STATE.customWeights || Object.keys(STATE.customWeights).length === 0) {
      initDefaultCustomWeights();
      return;
    }
    const next = {};
    let sum = 0;
    elig.forEach((id) => {
      const v = Number(STATE.customWeights[id] || 0);
      next[id] = Number.isFinite(v) && v >= 0 ? v : 0;
      sum += next[id];
    });
    STATE.customWeights = next;
    if (sum <= 0) initDefaultCustomWeights();
  }

  function computeCustomPortfolioStats() {
    const reg = getActiveRegimeData();
    const elig = reg.ativos_elegiveis;
    const rawPct = elig.map((id) => Math.max(0, Number(STATE.customWeights[id] || 0)));
    const rawSum = rawPct.reduce((a, b) => a + b, 0);
    if (rawSum <= 1e-9) {
      return { valid: false, rawSum: 0 };
    }
    const w = rawPct.map((p) => p / rawSum);

    const muMap = reg.mu_mensal_map || {};
    const covMat = reg.cov_mensal || [];
    const muVec = elig.map((id) => Number(muMap[id] || 0));

    // Retorno mensal esperado e volatilidade pela matriz de covariância de 10 anos
    let muP = 0;
    for (let i = 0; i < w.length; i++) muP += w[i] * muVec[i];

    let varP = 0;
    if (covMat.length === w.length) {
      for (let i = 0; i < w.length; i++) {
        for (let j = 0; j < w.length; j++) {
          varP += w[i] * covMat[i][j] * w[j];
        }
      }
    }
    varP = Math.max(varP, 0);
    const volPM = Math.sqrt(varP);
    const volAa = volPM * Math.sqrt(12.0);
    const retRealAa = Math.pow(1.0 + muP, 12.0) - 1.0;
    const sharpe = volAa > 1e-12 ? (retRealAa - reg.rf_real_aa) / volAa : 0.0;

    // Max Drawdown, VaR 95% e CVaR 95% reais na janela histórica comum dos ativos com peso > 0
    const sm = STATE.data.series_mensais;
    const assetsById = {};
    STATE.data.ativos.forEach((a) => (assetsById[a.id_ativo] = a));

    let maxDd = 0;
    let var95 = 0;
    let cvar95 = 0;
    let omega = 1.0;
    let lpm1Aa = 0.0;
    let downsideAa = 0.0;
    let beta = 0.0;
    let sortino = 0.0;
    let treynor = 0.0;
    let modiglianiM2 = reg.rf_real_aa;
    if (sm && sm.datas && sm.datas.length) {
      const activeIdx = [];
      for (let i = 0; i < elig.length; i++) {
        if (w[i] > 1e-6) activeIdx.push(i);
      }
      const realSeriesByPos = {};
      activeIdx.forEach((pos) => {
        const aid = elig[pos];
        const raw = sm.ativos[aid] || [];
        const ir = Number(assetsById[aid]?.aliquota_ir ?? 0.15);
        const validVals = [];
        const validIdx = [];
        for (let t = 0; t < sm.datas.length; t++) {
          if (raw[t] !== null && raw[t] !== undefined && Number.isFinite(raw[t])) {
            validVals.push(raw[t]);
            validIdx.push(t);
          }
        }
        const netVals = netMonthlySeries(validVals, ir);
        const fullArr = new Array(sm.datas.length).fill(null);
        for (let k = 0; k < validIdx.length; k++) {
          const t = validIdx[k];
          fullArr[t] = (1.0 + netVals[k]) / (1.0 + sm.ipca[t]) - 1.0;
        }
        realSeriesByPos[pos] = fullArr;
      });

      const cdiNetAll = netMonthlySeries(sm.cdi, 0.15);
      const cdiRealAll = cdiNetAll.map((c, t) => (1.0 + c) / (1.0 + sm.ipca[t]) - 1.0);
      const bovaRaw = sm.ativos["BOVA11"] || [];
      const bovaRealAll = new Array(sm.datas.length).fill(null);
      const bVals = [];
      const bIdx = [];
      for (let t = 0; t < sm.datas.length; t++) {
        if (bovaRaw[t] !== null && bovaRaw[t] !== undefined && Number.isFinite(bovaRaw[t])) {
          bVals.push(bovaRaw[t]);
          bIdx.push(t);
        }
      }
      const bNet = netMonthlySeries(bVals, 0.15);
      for (let k = 0; k < bIdx.length; k++) {
        const t = bIdx[k];
        bovaRealAll[t] = (1.0 + bNet[k]) / (1.0 + sm.ipca[t]) - 1.0;
      }

      const portHist = [];
      const cdiHist = [];
      const bovaHist = [];
      const portForBeta = [];
      for (let t = 0; t < sm.datas.length; t++) {
        let ok = true;
        let rPort = 0;
        for (let k = 0; k < activeIdx.length; k++) {
          const pos = activeIdx[k];
          const val = realSeriesByPos[pos][t];
          if (val === null || val === undefined || !Number.isFinite(val)) {
            ok = false;
            break;
          }
          rPort += w[pos] * val;
        }
        if (ok) {
          portHist.push(rPort);
          cdiHist.push(cdiRealAll[t]);
          if (bovaRealAll[t] !== null) {
            portForBeta.push(rPort);
            bovaHist.push(bovaRealAll[t]);
          }
        }
      }

      if (portHist.length >= 2) {
        let wealth = 1.0;
        let peak = 1.0;
        let ddSq = 0;
        let shortSum = 0;
        for (let i = 0; i < portHist.length; i++) {
          wealth *= 1.0 + portHist[i];
          if (wealth > peak) peak = wealth;
          const dd = wealth / peak - 1.0;
          if (dd < maxDd) maxDd = dd;
          const diffC = Math.min(portHist[i] - cdiHist[i], 0);
          ddSq += diffC * diffC;
          shortSum += Math.max(cdiHist[i] - portHist[i], 0);
        }
        downsideAa = Math.sqrt(ddSq / portHist.length) * Math.sqrt(12.0);
        lpm1Aa = (shortSum / portHist.length) * 12.0;
        sortino = downsideAa > 1e-12 ? (retRealAa - reg.rf_real_aa) / downsideAa : 0.0;
        omega = computeOmegaArr(portHist, cdiHist);
        beta = computeBetaArr(portForBeta, bovaHist);
        const benchVolAa = bovaHist.length >= 2 ? stdSample(bovaHist) * Math.sqrt(12.0) : 0.0;
        treynor = Math.abs(beta) >= 0.05 ? (retRealAa - reg.rf_real_aa) / beta : 0.0;
        modiglianiM2 = reg.rf_real_aa + sharpe * benchVolAa;

        const sorted = portHist.slice().sort((a, b) => a - b);
        var95 = percentileSorted(sorted, 5);
        let tSum = 0;
        let tCnt = 0;
        for (let i = 0; i < sorted.length; i++) {
          if (sorted[i] <= var95) {
            tSum += sorted[i];
            tCnt++;
          }
        }
        cvar95 = tCnt > 0 ? tSum / tCnt : var95;
      }
    }

    // Interpola o retorno da Fronteira Eficiente para o mesmo nível de volatilidade
    const frontier = reg.fronteira_eficiente || [];
    let frontierRetAtVol = null;
    if (frontier.length >= 2) {
      const sortedF = frontier.slice().sort((a, b) => a.volatilidade_aa - b.volatilidade_aa);
      if (volAa <= sortedF[0].volatilidade_aa) {
        frontierRetAtVol = sortedF[0].retorno_real_aa;
      } else if (volAa >= sortedF[sortedF.length - 1].volatilidade_aa) {
        frontierRetAtVol = sortedF[sortedF.length - 1].retorno_real_aa;
      } else {
        for (let i = 0; i < sortedF.length - 1; i++) {
          const a = sortedF[i];
          const b = sortedF[i + 1];
          if (volAa >= a.volatilidade_aa && volAa <= b.volatilidade_aa) {
            const span = b.volatilidade_aa - a.volatilidade_aa;
            const t = span > 1e-12 ? (volAa - a.volatilidade_aa) / span : 0;
            frontierRetAtVol = a.retorno_real_aa + t * (b.retorno_real_aa - a.retorno_real_aa);
            break;
          }
        }
      }
    }

    return {
      valid: true,
      rawSum,
      retorno_real_aa: retRealAa,
      volatilidade_aa: volAa,
      lpm1_aa: lpm1Aa,
      downside_deviation_aa: downsideAa,
      beta_ibov: beta,
      omega_ratio: omega,
      sharpe_ratio: sharpe,
      sortino_ratio: sortino,
      treynor_ratio: treynor,
      modigliani_m2: modiglianiM2,
      max_drawdown: maxDd,
      var_95_mensal: var95,
      cvar_95_mensal: cvar95,
      mu_mensal_real: muP,
      vol_mensal_real: volPM,
      frontierRetAtVol,
    };
  }

  function renderCustomBuilderControls() {
    ensureCustomWeightsForRegime();
    const reg = getActiveRegimeData();
    const assetsById = {};
    STATE.data.ativos.forEach((a) => (assetsById[a.id_ativo] = a));

    const grid = document.getElementById("custom-builder-grid");
    grid.innerHTML = reg.ativos_elegiveis
      .map((id) => {
        const meta = assetsById[id] || { nome: id, classe: "" };
        const pct = Number(STATE.customWeights[id] || 0);
        return `
          <div class="builder-item ${pct > 0 ? "active-weight" : ""}" data-builder-card="${id}">
            <div class="builder-item-top">
              <div style="min-width:0">
                <div class="builder-item-name" title="${meta.nome}">${id}</div>
                <div class="builder-item-sub">${meta.classe.replace(/_/g, " ")}</div>
              </div>
              <div style="display:flex;align-items:center;gap:4px">
                <input type="number" class="builder-pct-input" data-custom-num="${id}" value="${pct}" min="0" max="100" step="1" />
                <span style="font-size:0.78rem;color:#64748b">%</span>
              </div>
            </div>
            <input type="range" class="range-slider" data-custom-range="${id}" value="${pct}" min="0" max="100" step="1" />
          </div>`;
      })
      .join("");

    grid.querySelectorAll("[data-custom-range]").forEach((rng) => {
      rng.addEventListener("input", () => {
        const id = rng.dataset.customRange;
        const val = Math.max(0, Math.min(100, parseFloat(rng.value) || 0));
        STATE.customWeights[id] = val;
        const numEl = grid.querySelector(`[data-custom-num="${id}"]`);
        if (numEl) numEl.value = String(val);
        const card = grid.querySelector(`[data-builder-card="${id}"]`);
        if (card) card.classList.toggle("active-weight", val > 0);
        updateCustomComparisonAndFrontier();
      });
    });

    grid.querySelectorAll("[data-custom-num]").forEach((numEl) => {
      numEl.addEventListener("input", () => {
        const id = numEl.dataset.customNum;
        const val = Math.max(0, Math.min(100, parseFloat(numEl.value) || 0));
        STATE.customWeights[id] = val;
        const rng = grid.querySelector(`[data-custom-range="${id}"]`);
        if (rng) rng.value = String(val);
        const card = grid.querySelector(`[data-builder-card="${id}"]`);
        if (card) card.classList.toggle("active-weight", val > 0);
        updateCustomComparisonAndFrontier();
      });
    });
  }

  function getFrontierAxisConfig(optIndex) {
    if (optIndex === "omega") {
      return {
        xKey: "lpm1_aa",
        xScale: 100,
        xUnit: "%",
        xLabel: "Perda Média Abaixo do CDI — LPM₁ (% a.a.)",
        curveName: "Fronteira Eficiente de Omega (Ω)",
        title: "Fronteira Eficiente — Índice Omega (Ω)",
        desc: "No espaço natural do Omega (Perda Média Abaixo do CDI × Retorno Real), a inclinação a partir do CDI é literalmente Ω − 1.",
        showTeorica: false,
      };
    }
    if (optIndex === "sortino") {
      return {
        xKey: "downside_deviation_aa",
        xScale: 100,
        xUnit: "%",
        xLabel: "Downside Deviation — Risco de Queda (% a.a.)",
        curveName: "Fronteira Eficiente de Sortino",
        title: "Fronteira Eficiente — Índice de Sortino",
        desc: "Mede retorno real em função apenas da oscilação negativa (meses abaixo do CDI).",
        showTeorica: false,
      };
    }
    if (optIndex === "treynor") {
      return {
        xKey: "beta_ibov",
        xScale: 1,
        xUnit: "",
        xLabel: "Beta Sistêmico vs. Ibovespa (β)",
        curveName: "Fronteira de Treynor (Beta vs. Retorno)",
        title: "Fronteira Eficiente — Índice de Treynor",
        desc: "Relaciona o retorno real à exposição sistêmica ao Ibovespa (Beta). Quanto mais à esquerda e acima, menor dependência da bolsa local.",
        showTeorica: false,
      };
    }
    return {
      xKey: "volatilidade_aa",
      xScale: 100,
      xUnit: "%",
      xLabel: "Volatilidade Anualizada (%)",
      curveName: "Fronteira Prática Markowitz (Teto 20% RF Priv.)",
      title:
        optIndex === "modigliani"
          ? "Fronteira Eficiente — Modigliani (M²) / Markowitz"
          : "Fronteira Eficiente — Markowitz / Índice Sharpe",
      desc: "Linha azul: melhor retorno para cada volatilidade respeitando o teto de 20% em Crédito Privado. Linha tracejada: fronteira teórica irrestrita.",
      showTeorica: true,
    };
  }

  function renderFrontierChart(customStats, targetDivId = "chart-frontier", showCustomDiamond = false) {
    const el = document.getElementById(targetDivId);
    if (!el) return;

    const reg = getActiveRegimeData();
    const optBundle = getActiveOptBundle();
    const carteiras = optBundle.carteiras;
    const axisCfg = getFrontierAxisConfig(STATE.optIndex);

    // Atualiza títulos dos gráficos de fronteira
    if (targetDivId === "chart-frontier") {
      const tEl = document.getElementById("frontier-chart-title");
      const dEl = document.getElementById("frontier-chart-desc");
      if (tEl) tEl.textContent = axisCfg.title;
      if (dEl) dEl.textContent = axisCfg.desc;
    } else if (targetDivId === "chart-frontier-custom") {
      const t3El = document.getElementById("frontier-tab3-title");
      if (t3El) t3El.textContent = `Posição do Seu Portfólio na ${axisCfg.title}`;
    }

    const assetsById = {};
    STATE.data.ativos.forEach((a) => (assetsById[a.id_ativo] = a));

    const frontier =
      optBundle.fronteira_curva && optBundle.fronteira_curva.length >= 2
        ? optBundle.fronteira_curva
        : reg.fronteira_eficiente || [];
    const frontierTeorica = reg.fronteira_teorica || [];
    const activeAssets10y = reg.ativos_elegiveis.map((id) => assetsById[id]).filter(Boolean);

    const getX = (obj) => Number(obj[axisCfg.xKey] ?? obj.volatilidade_aa ?? 0) * axisCfg.xScale;
    const xFmt = axisCfg.xUnit === "%" ? "%{x:.2f}%" : "%{x:.2f}";

    const traces = [
      {
        type: "scatter",
        mode: "markers+text",
        name: "Grandes Blocos",
        x: activeAssets10y.map(getX),
        y: activeAssets10y.map((a) => a.retorno_real_aa * 100),
        text: activeAssets10y.map((a) => a.id_ativo),
        textposition: "bottom center",
        textfont: { size: 9, color: "#64748b" },
        marker: { size: 8, color: "#94a3b8", opacity: 0.78 },
        hovertemplate: `<b>%{text}</b><br>${axisCfg.xLabel}: ${xFmt}<br>Ret. Real: %{y:.2f}%<extra></extra>`,
      },
      {
        type: "scatter",
        mode: "lines",
        name: axisCfg.curveName,
        x: frontier.map(getX),
        y: frontier.map((p) => p.retorno_real_aa * 100),
        line: { color: "#1d4ed8", width: 3 },
        hovertemplate: `${axisCfg.xLabel}: ${xFmt}<br>Ret. Real: %{y:.2f}%<extra>${axisCfg.curveName}</extra>`,
      },
    ];

    if (axisCfg.showTeorica && frontierTeorica.length >= 2) {
      traces.push({
        type: "scatter",
        mode: "lines",
        name: "Fronteira Teórica (Irrestrita)",
        x: frontierTeorica.map((p) => p.volatilidade_aa * 100),
        y: frontierTeorica.map((p) => p.retorno_real_aa * 100),
        line: { color: "#94a3b8", width: 1.5, dash: "dash" },
        hovertemplate: "Vol: %{x:.2f}%<br>Ret. Real: %{y:.2f}%<extra>Teórica Irrestrita</extra>",
      });
    }

    const portColors = { conservadora: "#059669", equilibrada: "#2563eb", arrojada: "#dc2626" };
    ["conservadora", "equilibrada", "arrojada"].forEach((k) => {
      const c = carteiras[k];
      traces.push({
        type: "scatter",
        mode: "markers",
        name: PORT_LABELS[k],
        x: [getX(c)],
        y: [c.retorno_real_aa * 100],
        marker: {
          symbol: "star",
          size: STATE.area2Port === k ? 18 : 13,
          color: portColors[k],
          line: { width: 1.5, color: "#ffffff" },
        },
        hovertemplate:
          `<b>${PORT_LABELS[k]}</b><br>` +
          `${axisCfg.xLabel}: ${xFmt}<br>` +
          `Ret. Real: %{y:.2f}%<br>` +
          `${formatSelectedIndexBadge(c)}<extra></extra>`,
      });
    });

    if (showCustomDiamond && customStats && customStats.valid) {
      traces.push({
        type: "scatter",
        mode: "markers+text",
        name: "★ Seu Portfólio",
        x: [getX(customStats)],
        y: [customStats.retorno_real_aa * 100],
        text: ["Seu Portfólio"],
        textposition: "top center",
        textfont: { size: 10, color: "#6d28d9" },
        marker: {
          symbol: "diamond",
          size: 16,
          color: "#7c3aed",
          line: { width: 2, color: "#ffffff" },
        },
        hovertemplate:
          `<b>★ Seu Portfólio</b><br>${axisCfg.xLabel}: ${xFmt}<br>Ret. Real: %{y:.2f}%<br>` +
          `Omega: ${fmtNum(customStats.omega_ratio, 2)} | Sharpe: ${fmtNum(customStats.sharpe_ratio)}<extra></extra>`,
      });
    }

    Plotly.newPlot(
      targetDivId,
      traces,
      getResponsivePlotlyLayout({
        margin: { l: 56, r: 18, t: 16, b: 60 },
        xaxis: { title: axisCfg.xLabel, gridcolor: "#e2e8f0" },
        yaxis: { title: "Retorno Real Líquido a.a. (%)", gridcolor: "#e2e8f0" },
        legend: { orientation: "h", y: -0.3 },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
      }),
      getPlotlyConfig()
    );
  }

  function updateCustomComparisonAndFrontier() {
    const reg = getActiveRegimeData();
    const carteiras = getActiveCarteiras();
    const cs = computeCustomPortfolioStats();

    const badge = document.getElementById("custom-sum-badge");
    const hint = document.getElementById("custom-frontier-hint");
    if (!cs.valid) {
      badge.textContent = "Soma dos pesos: 0,0%";
      badge.className = "sum-badge sum-warn";
      hint.textContent = "Adicione percentuais em pelo menos um ativo para simular seu portfólio.";
    } else {
      const diff100 = Math.abs(cs.rawSum - 100);
      badge.textContent =
        diff100 < 0.05
          ? "Soma dos pesos: 100,0% ✓"
          : `Soma atual: ${fmtNum(cs.rawSum, 1)}% (cálculo proporcional automático — clique em Normalizar p/ 100%)`;
      badge.className = `sum-badge ${diff100 < 0.05 ? "sum-ok" : "sum-warn"}`;

      if (cs.frontierRetAtVol !== null) {
        const gap = cs.frontierRetAtVol - cs.retorno_real_aa;
        hint.innerHTML =
          gap > 0.001
            ? `Para a mesma volatilidade (<strong>${fmtPct(cs.volatilidade_aa)}</strong>), a Fronteira Eficiente entrega <strong>${fmtPct(cs.frontierRetAtVol)} real a.a.</strong> (diferença de ${fmtPct(gap)} a.a.).`
            : `Excelente eficiência! Seu portfólio está praticamente colado na Fronteira Eficiente para ${fmtPct(cs.volatilidade_aa)} de volatilidade.`;
      } else {
        hint.textContent = "";
      }
    }

    const rows = [];
    if (cs.valid) {
      rows.push({
        label: "★ Seu Portfólio Personalizado",
        cls: "row-custom-highlight",
        ...cs,
      });
    }
    ["conservadora", "equilibrada", "arrojada"].forEach((k) => {
      rows.push({ label: PORT_LABELS[k], cls: "", ...carteiras[k] });
    });

    document.getElementById("custom-compare-tbody").innerHTML = rows
      .map(
        (r) => `
        <tr class="${r.cls}">
          <td>${r.label}</td>
          <td class="num ${r.retorno_real_aa >= 0 ? "val-pos" : "val-neg"}">${fmtPct(r.retorno_real_aa)}</td>
          <td class="num">${fmtPct(r.volatilidade_aa)}</td>
          <td class="num"><span class="omega-pill ${(r.omega_ratio ?? 1) >= 1.25 ? "omega-good" : "omega-mid"}">${fmtNum(r.omega_ratio ?? 1, 2)}</span></td>
          <td class="num">${fmtNum(r.sharpe_ratio)}</td>
          <td class="num">${fmtNum(r.sortino_ratio ?? 0)}</td>
          <td class="num">${fmtNum(r.treynor_ratio ?? 0)}</td>
          <td class="num">${fmtPct(r.modigliani_m2 ?? 0)}</td>
          <td class="num val-neg">${fmtPct(r.max_drawdown)}</td>
        </tr>`
      )
      .join("");

    if (STATE.activeTab === "tab-2") {
      renderFrontierChart(cs, "chart-frontier", false);
    }
    if (STATE.activeTab === "tab-3") {
      renderFrontierChart(cs, "chart-frontier-custom", true);
    }

    // Se o Simulador FIRE estiver usando o Portfólio Personalizado, atualiza também a Aba 5!
    const fireSelect = document.getElementById("fire-portfolio");
    if (fireSelect && fireSelect.value === "custom" && STATE.activeTab === "tab-5") {
      renderArea4();
    }
  }

  // ---------------------------------------------------------------------------
  // ÁREA 2: Alocação Ótima, Tabela Prática de Montagem, Fronteira e Correlação
  // ---------------------------------------------------------------------------
  function renderArea2() {
    const reg = getActiveRegimeData();
    const optBundle = getActiveOptBundle();
    const carteiras = optBundle.carteiras;
    const assetsById = {};
    STATE.data.ativos.forEach((a) => {
      assetsById[a.id_ativo] = a;
    });

    // Explicação de quando usar o índice de otimização selecionado
    const whenBox = document.getElementById("opt-index-when");
    if (whenBox) {
      whenBox.innerHTML =
        `<strong>Quando usar ${optBundle.titulo}:</strong> ${optBundle.quando_usar}`;
    }

    // Nota curta sobre o ótimo irrestrito (mesma aba)
    const unc = reg.otimo_irrestrito_sharpe;
    const uncShort = document.getElementById("unconstrained-short-note");
    if (unc && uncShort) {
      const topPieces = Object.entries(unc.pesos || {})
        .filter(([, w]) => w >= 0.05)
        .sort((a, b) => b[1] - a[1])
        .map(([aid, w]) => `${aid} (${fmtPct(w, 1)})`)
        .join(" + ");
      uncShort.innerHTML =
        `Nota: o otimizador teórico sem travas concentraria quase tudo em ${topPieces} (vol. ${fmtPct(unc.volatilidade_aa)}); ` +
        `por prudência limitamos Crédito Privado em 20% e usamos faixas de volatilidade por perfil. ` +
        `<a href="educacional.html#credito-privado" class="inline-edu-link">Por quê? →</a>`;
    }

    // Cards das 3 carteiras destacando o índice selecionado
    const container = document.getElementById("portfolio-summary-cards");
    container.innerHTML = ["conservadora", "equilibrada", "arrojada"]
      .map((key) => {
        const c = carteiras[key];
        const selectedCls = STATE.area2Port === key ? "selected" : "";
        return `
          <div class="port-card ${selectedCls}" data-select-port="${key}">
            <div class="port-card-title">
              <h4>${PORT_LABELS[key]}</h4>
              <span class="omega-pill omega-good">${formatSelectedIndexBadge(c)}</span>
            </div>
            <p class="port-card-desc">${PORT_DESCRIPTIONS[key]}</p>
            <div class="port-metrics-row">
              <div class="port-metric-item"><span>Ret. Real a.a.</span><strong class="${c.retorno_real_aa >= 0 ? "val-pos" : "val-neg"}">${fmtPct(c.retorno_real_aa)}</strong></div>
              <div class="port-metric-item"><span>Volatilidade</span><strong>${fmtPct(c.volatilidade_aa)}</strong></div>
              <div class="port-metric-item"><span>Omega (Ω)</span><strong>${fmtNum(c.omega_ratio ?? 1, 2)}</strong></div>
              <div class="port-metric-item"><span>Sharpe</span><strong>${fmtNum(c.sharpe_ratio)}</strong></div>
              <div class="port-metric-item"><span>Sortino</span><strong>${fmtNum(c.sortino_ratio)}</strong></div>
              <div class="port-metric-item"><span>Modigliani M²</span><strong>${fmtPct(c.modigliani_m2 ?? 0)}</strong></div>
            </div>
          </div>`;
      })
      .join("");

    container.querySelectorAll("[data-select-port]").forEach((el) => {
      el.addEventListener("click", () => {
        STATE.area2Port = el.dataset.selectPort;
        syncMiniTabs("area2-portfolio-tabs", STATE.area2Port);
        renderArea2();
      });
    });

    // Tabela Prática: Como Montar a Carteira
    const selCart = carteiras[STATE.area2Port];
    document.getElementById("recipe-title").textContent =
      `Como Montar na Prática — ${PORT_LABELS[STATE.area2Port]} (via ${optBundle.titulo})`;
    document.getElementById("recipe-brl-col").textContent = `Valor (p/ ${fmtBRL(STATE.recipeAmount)})`;

    const recipeRows = reg.ativos_elegiveis
      .map((id) => ({
        id,
        meta: assetsById[id] || { nome: id, classe: "-", retorno_real_aa: 0 },
        w: selCart.pesos[id] || 0,
        pcr: selCart.contribuicao_percentual_risco[id] || 0,
      }))
      .filter((r) => r.w >= 0.001)
      .sort((a, b) => b.w - a.w);

    const imovelNote = document.getElementById("imovel-weight-note");
    const imovelWeight = selCart.pesos["IMOVEL_RESIDENCIAL"] || 0;
    if (STATE.regime === "com_imoveis" && imovelWeight < 0.001 && assetsById["IMOVEL_RESIDENCIAL"]) {
      const im = assetsById["IMOVEL_RESIDENCIAL"];
      imovelNote.innerHTML =
        `<strong>Nota sobre Imóveis neste perfil:</strong> Com as premissas atuais acima (retorno real líquido de ${fmtPct(im.retorno_real_aa)} a.a. e volatilidade de ${fmtPct(im.volatilidade_aa)}), o otimizador atribuiu <strong>0%</strong> ao <em>${im.nome}</em>. Experimente aumentar o yield de aluguel ou a valorização no painel <strong>🏠 Personalize as Premissas do Seu Imóvel</strong> logo acima para ver o imóvel entrar automaticamente na carteira!`;
      imovelNote.classList.remove("hidden");
    } else {
      imovelNote.classList.add("hidden");
    }

    document.getElementById("recipe-tbody").innerHTML = recipeRows
      .map(
        (r) => `
        <tr>
          <td><strong>${r.meta.nome}</strong> <small style="color:#64748b">(${r.id})</small></td>
          <td><span class="class-pill">${r.meta.classe}</span></td>
          <td>${CLASS_ROLE[r.meta.classe] || "Diversificação"}</td>
          <td class="num"><strong>${fmtPct(r.w, 1)}</strong></td>
          <td class="num"><strong>${fmtBRL(r.w * STATE.recipeAmount)}</strong></td>
          <td class="num">${fmtPct(r.pcr, 1)}</td>
          <td class="num ${r.meta.retorno_real_aa >= 0 ? "val-pos" : "val-neg"}">${fmtPct(r.meta.retorno_real_aa)}</td>
        </tr>`
      )
      .join("");

    // Gráfico Fronteira Eficiente Adaptativa (Aba 2)
    renderFrontierChart(null, "chart-frontier", false);

    // Pesos + Contribuição Percentual de Risco (PCR) + MCR no hover
    document.getElementById("weights-chart-title").textContent =
      `Pesos × Contribuição ao Risco — ${PORT_LABELS[STATE.area2Port]}`;

    const eligible = reg.ativos_elegiveis
      .map((id) => ({
        id,
        w: (selCart.pesos[id] || 0) * 100,
        pcr: (selCart.contribuicao_percentual_risco[id] || 0) * 100,
        mcr: (selCart.contribuicao_marginal_risco[id] || 0) * 100,
      }))
      .filter((x) => x.w > 0.1 || Math.abs(x.pcr) > 0.5)
      .sort((a, b) => b.w - a.w);

    Plotly.newPlot(
      "chart-weights",
      [
        {
          type: "bar",
          name: "Peso Alocado (%)",
          x: eligible.map((e) => e.id),
          y: eligible.map((e) => e.w),
          marker: { color: "#2563eb" },
          customdata: eligible.map((e) => e.mcr),
          hovertemplate: "<b>%{x}</b><br>Peso: %{y:.2f}%<br>MCR: %{customdata:.2f}% a.a.<extra></extra>",
        },
        {
          type: "bar",
          name: "Contribuição % ao Risco (PCR)",
          x: eligible.map((e) => e.id),
          y: eligible.map((e) => e.pcr),
          marker: { color: "#f59e0b" },
          customdata: eligible.map((e) => e.mcr),
          hovertemplate: "<b>%{x}</b><br>PCR: %{y:.2f}%<br>MCR: %{customdata:.2f}% a.a.<extra></extra>",
        },
      ],
      getResponsivePlotlyLayout({
        barmode: "group",
        margin: { l: 50, r: 16, t: 16, b: 68 },
        yaxis: { title: "Participação (%)", gridcolor: "#e2e8f0" },
        xaxis: { tickangle: -20 },
        legend: { orientation: "h", y: -0.28 },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
      }),
      getPlotlyConfig()
    );

    // Matriz de Correlação
    const corr = reg.matriz_correlacao;
    const textVals = corr.valores.map((row) => row.map((v) => v.toFixed(2)));
    Plotly.newPlot(
      "chart-corr",
      [
        {
          type: "heatmap",
          z: corr.valores,
          x: corr.ativos,
          y: corr.ativos,
          zmin: -1,
          zmax: 1,
          colorscale: "RdBu",
          reversescale: true,
          text: textVals,
          texttemplate: "%{text}",
          textfont: { size: 9 },
          hovertemplate: "%{x} × %{y}<br>Correlação: %{z:.3f}<extra></extra>",
        },
      ],
      getResponsivePlotlyLayout({
        margin: { l: 135, r: 24, t: 16, b: 105 },
        xaxis: { tickangle: -35 },
        yaxis: { autorange: "reversed" },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
      }),
      getPlotlyConfig()
    );
  }

  // ---------------------------------------------------------------------------
  // ÁREA 3: Cone de Monte Carlo & Probabilidade de Retorno Real Negativo
  // ---------------------------------------------------------------------------
  function renderArea3() {
    const reg = getActiveRegimeData();
    const optBundle = getActiveOptBundle();
    const mcAll = (reg.monte_carlo_por_indice && reg.monte_carlo_por_indice[STATE.optIndex]) || reg.monte_carlo;
    const mc = mcAll[STATE.area3Port];
    const selPort = optBundle.carteiras[STATE.area3Port];
    const scale = STATE.mcInitialCapital / (mc.patrimonio_base || 100);
    const anos = mc.anos;
    const p = mc.percentis;

    const coneTitle = document.getElementById("mc-cone-title");
    if (coneTitle) {
      coneTitle.textContent = `Cone de Monte Carlo — ${PORT_LABELS[STATE.area3Port]} (${optBundle.titulo})`;
    }
    const tableTitle = document.getElementById("mc-table-title");
    if (tableTitle) {
      tableTitle.textContent = `Tabela de Convergência Real — Otimizada via ${optBundle.titulo}`;
    }
    const summaryBox = document.getElementById("mc-active-portfolio-summary");
    if (summaryBox && selPort) {
      const topWeights = Object.entries(selPort.pesos || {})
        .filter(([, w]) => w >= 0.01)
        .sort((a, b) => b[1] - a[1])
        .map(([aid, w]) => `${aid} (${fmtPct(w, 1)})`)
        .join(" + ");
      summaryBox.innerHTML =
        `<strong>Simulando ${PORT_LABELS[STATE.area3Port]} via ${optBundle.titulo}:</strong> ` +
        `Retorno Real Esperado <strong>${fmtPct(selPort.retorno_real_aa)} a.a.</strong> • Vol <strong>${fmtPct(selPort.volatilidade_aa)}</strong><br>` +
        `<span style="font-size:0.79rem;color:#4c1d95">Pesos: ${topWeights}</span>`;
    }

    const p10 = p.p10.map((v) => v * scale);
    const p25 = p.p25.map((v) => v * scale);
    const p50 = p.p50.map((v) => v * scale);
    const p75 = p.p75.map((v) => v * scale);
    const p90 = p.p90.map((v) => v * scale);

    Plotly.newPlot(
      "chart-mc-cone",
      [
        {
          type: "scatter",
          mode: "lines",
          name: "P90 (Otimista)",
          x: anos,
          y: p90,
          line: { color: "rgba(37,99,235,0.25)", width: 1 },
          hovertemplate: "Ano %{x}<br>P90: R$ %{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: "Faixa P10–P90",
          x: anos,
          y: p10,
          fill: "tonexty",
          fillcolor: "rgba(37,99,235,0.12)",
          line: { color: "rgba(37,99,235,0.25)", width: 1 },
          hovertemplate: "Ano %{x}<br>P10: R$ %{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: "P75",
          x: anos,
          y: p75,
          line: { color: "rgba(37,99,235,0.45)", width: 1 },
          hovertemplate: "Ano %{x}<br>P75: R$ %{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: "Faixa P25–P75",
          x: anos,
          y: p25,
          fill: "tonexty",
          fillcolor: "rgba(37,99,235,0.22)",
          line: { color: "rgba(37,99,235,0.45)", width: 1 },
          hovertemplate: "Ano %{x}<br>P25: R$ %{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines+markers",
          name: "Mediana (P50)",
          x: anos,
          y: p50,
          line: { color: "#1d4ed8", width: 3 },
          marker: { size: 5 },
          hovertemplate: "Ano %{x}<br>Mediana Real: R$ %{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: "Capital Inicial Real",
          x: [0, anos[anos.length - 1]],
          y: [STATE.mcInitialCapital, STATE.mcInitialCapital],
          line: { color: "#dc2626", width: 1.5, dash: "dash" },
          hoverinfo: "skip",
        },
      ],
      getResponsivePlotlyLayout({
        margin: { l: 74, r: 18, t: 16, b: 48 },
        xaxis: { title: "Anos de Acumulação", gridcolor: "#e2e8f0" },
        yaxis: { title: "Patrimônio Real (R$)", tickprefix: "R$ ", gridcolor: "#e2e8f0" },
        legend: { orientation: "h", y: -0.24 },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
      }),
      getPlotlyConfig()
    );

    const yearsNeg = mcAll.equilibrada.prob_negativo_por_ano.map((r) => r.ano);
    const negTraces = [
      { key: "conservadora", color: "#059669" },
      { key: "equilibrada", color: "#2563eb" },
      { key: "arrojada", color: "#dc2626" },
    ].map(({ key, color }) => ({
      type: "scatter",
      mode: "lines+markers",
      name: PORT_LABELS[key],
      x: yearsNeg,
      y: mcAll[key].prob_negativo_por_ano.map((r) => r.prob_retorno_real_negativo * 100),
      line: { color, width: STATE.area3Port === key ? 3.5 : 2 },
      marker: { size: STATE.area3Port === key ? 7 : 5 },
      hovertemplate: `<b>${PORT_LABELS[key]}</b><br>Ano %{x}: %{y:.1f}% de chance de perda real<extra></extra>`,
    }));

    Plotly.newPlot(
      "chart-mc-neg",
      negTraces,
      getResponsivePlotlyLayout({
        margin: { l: 56, r: 18, t: 16, b: 48 },
        xaxis: { title: "Horizonte (Anos)", gridcolor: "#e2e8f0" },
        yaxis: { title: "Prob. Retorno Real < 0 (%)", rangemode: "tozero", gridcolor: "#e2e8f0" },
        legend: { orientation: "h", y: -0.24 },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
      }),
      getPlotlyConfig()
    );

    const checkpoints = [1, 2, 3, 5, 10, 15, 20].filter((y) => y <= yearsNeg.length);
    document.getElementById("mc-prob-tbody").innerHTML = checkpoints
      .map((ano) => {
        const idx = ano - 1;
        const pCons = mcAll.conservadora.prob_negativo_por_ano[idx].prob_retorno_real_negativo;
        const pEq = mcAll.equilibrada.prob_negativo_por_ano[idx].prob_retorno_real_negativo;
        const pArr = mcAll.arrojada.prob_negativo_por_ano[idx].prob_retorno_real_negativo;
        const selRow = mc.prob_negativo_por_ano[idx];
        return `
          <tr>
            <td><strong>Ano ${ano}</strong></td>
            <td class="num">${fmtPct(pCons, 1)}</td>
            <td class="num">${fmtPct(pEq, 1)}</td>
            <td class="num ${pArr > 0.1 ? "val-neg" : ""}">${fmtPct(pArr, 1)}</td>
            <td class="num"><strong>${fmtBRL(selRow.mediana_real * scale)}</strong></td>
            <td class="num">${fmtBRL(selRow.p10_real * scale)}</td>
            <td class="num">${fmtBRL(selRow.p90_real * scale)}</td>
          </tr>`;
      })
      .join("");
  }

  // ---------------------------------------------------------------------------
  // ÁREA 4: Simulador FIRE & Ciclo de Vida (100% Client-Side)
  // ---------------------------------------------------------------------------
  function runClientFireSim(params) {
    const {
      idadeAtual,
      idadeFire,
      expectativaVida,
      patrimonioInicial,
      aporteMensal,
      gastoBase,
      qtdFilhos,
      idadeCacula,
      regimeGasto,
      muMensalReal,
      volMensalReal,
      nSim = 800,
    } = params;

    const totalYears = Math.max(1, expectativaVida - idadeAtual);
    const totalMonths = totalYears * 12;
    const z = generateGaussianMatrix(nSim, totalMonths, 42);

    const idades = [];
    const gastosSelecionados = [];
    const gastosFixos = [];
    for (let y = 0; y <= totalYears; y++) {
      const idade = idadeAtual + y;
      idades.push(idade);
      gastosSelecionados.push(
        gastoMensalReal(gastoBase, idade, idadeAtual, qtdFilhos, idadeCacula, regimeGasto)
      );
      gastosFixos.push(gastoBase);
    }

    function simulatePaths(w0, startAge, fireAge, endAge, monthlyExpenses, contrib, zArr, zOffsetMonths) {
      const years = endAge - startAge;
      const wealth = new Float64Array(nSim);
      const ruined = new Uint8Array(nSim);
      wealth.fill(w0);

      const snapshots = new Array(years + 1);
      snapshots[0] = Float64Array.from(wealth);

      let mPtr = zOffsetMonths;
      for (let y = 0; y < years; y++) {
        const emUsufruto = startAge + y >= fireAge;
        const gastoM = monthlyExpenses[y];
        for (let m = 0; m < 12; m++) {
          for (let s = 0; s < nSim; s++) {
            const zVal = zArr[s * totalMonths + mPtr];
            let rM = muMensalReal + volMensalReal * zVal;
            if (rM < -0.95) rM = -0.95;
            if (emUsufruto) {
              if (!ruined[s]) {
                const nextW = wealth[s] * (1 + rM) - gastoM;
                if (nextW <= 0) {
                  wealth[s] = 0;
                  ruined[s] = 1;
                } else {
                  wealth[s] = nextW;
                }
              }
            } else {
              const nextW = wealth[s] * (1 + rM) + contrib;
              wealth[s] = nextW > 0 ? nextW : 0;
            }
          }
          mPtr++;
        }
        snapshots[y + 1] = Float64Array.from(wealth);
      }

      let ruinCount = 0;
      for (let s = 0; s < nSim; s++) ruinCount += ruined[s];
      return { ruinPct: ruinCount / nSim, snapshots };
    }

    const mainRun = simulatePaths(
      patrimonioInicial,
      idadeAtual,
      idadeFire,
      expectativaVida,
      gastosSelecionados,
      aporteMensal,
      z,
      0
    );

    const p10 = [];
    const p50 = [];
    const p90 = [];
    for (let y = 0; y <= totalYears; y++) {
      const sorted = Array.from(mainRun.snapshots[y]).sort((a, b) => a - b);
      p10.push(percentileSorted(sorted, 10));
      p50.push(percentileSorted(sorted, 50));
      p90.push(percentileSorted(sorted, 90));
    }

    const idxFire = Math.min(Math.max(0, idadeFire - idadeAtual), totalYears);
    const patrimonioNoFire = p50[idxFire];

    const anosUsufruto = Math.max(1, expectativaVida - idadeFire);
    const shapeFactors = [];
    for (let y = idxFire; y < totalYears; y++) {
      shapeFactors.push(gastosSelecionados[y] / gastoBase);
    }

    let lo = 0.005;
    let hi = 0.15;
    for (let iter = 0; iter < 18; iter++) {
      const mid = 0.5 * (lo + hi);
      const testExpenses = shapeFactors.map((f) => (mid / 12) * f);
      const res = simulatePaths(1.0, idadeFire, idadeFire, expectativaVida, testExpenses, 0, z, idxFire * 12);
      if (res.ruinPct <= 0.05) lo = mid;
      else hi = mid;
    }
    const swrAnual = lo;

    const rRealM = Math.max(muMensalReal, 0);
    const monthsUsufruto = anosUsufruto * 12;
    const rendaPerpetua = patrimonioNoFire * rRealM;
    const rendaConsumoPrincipal =
      rRealM > 1e-9
        ? patrimonioNoFire * (rRealM / (1 - Math.pow(1 + rRealM, -monthsUsufruto)))
        : patrimonioNoFire / monthsUsufruto;

    return {
      idades,
      p10,
      p50,
      p90,
      gastosSelecionados,
      gastosFixos,
      riscoRuina: mainRun.ruinPct,
      swrAnual,
      patrimonioNoFire,
      gastoInicioFire: gastosSelecionados[idxFire],
      rendaPerpetua,
      rendaConsumoPrincipal,
    };
  }

  function renderFireEducationalSection() {
    const el = document.getElementById("fire-edu-cards");
    if (!el) return;
    const edu = STATE.data.fire_config.embasamento_empirico || [];
    el.innerHTML = edu
      .map(
        (item) => `
        <div class="edu-card">
          <h4>${item.autor}</h4>
          <div class="edu-work">${item.obra}</div>
          <p>${item.resumo}</p>
        </div>`
      )
      .join("");
  }

  function renderArea4() {
    const portKey = document.getElementById("fire-portfolio").value;
    let cart;
    if (portKey === "custom") {
      const cs = computeCustomPortfolioStats();
      cart = cs.valid ? cs : getActiveCarteiras().equilibrada;
    } else {
      cart = getActiveCarteiras()[portKey];
    }

    let idadeAtual = parseInt(document.getElementById("fire-idade-atual").value, 10) || 35;
    let idadeFire = parseInt(document.getElementById("fire-idade-alvo").value, 10) || 55;
    let expectativaVida = parseInt(document.getElementById("fire-expectativa").value, 10) || 95;
    const patrimonioInicial = Math.max(0, parseFloat(document.getElementById("fire-patrimonio").value) || 0);
    const aporteMensal = Math.max(0, parseFloat(document.getElementById("fire-aporte").value) || 0);
    const gastoBase = Math.max(100, parseFloat(document.getElementById("fire-gasto-base").value) || 10000);
    const qtdFilhos = parseInt(document.getElementById("fire-qtd-filhos").value, 10) || 0;
    const caculaInput = document.getElementById("fire-idade-cacula");
    caculaInput.disabled = qtdFilhos === 0;
    const idadeCacula = Math.max(0, parseInt(caculaInput.value, 10) || 0);

    if (expectativaVida <= idadeAtual + 1) expectativaVida = idadeAtual + 2;
    if (idadeFire < idadeAtual) idadeFire = idadeAtual;
    if (idadeFire >= expectativaVida) idadeFire = expectativaVida - 1;

    const noteEl = document.getElementById("fire-empty-nest-note");
    if (qtdFilhos === 0) {
      noteEl.textContent = "Sem dependentes cadastrados: adicional de filhos = 0% em todo o horizonte.";
    } else {
      const idadeNinhoVazio = idadeAtual + Math.max(0, 23 - idadeCacula);
      const addLabel = qtdFilhos === 1 ? "+25%" : qtdFilhos === 2 ? "+45%" : "+60%";
      if (idadeCacula >= 23) {
        noteEl.textContent = `Filho mais novo já tem ${idadeCacula} anos (≥ 23): gatilho de Ninho Vazio já ativo (adicional 0%).`;
      } else {
        noteEl.textContent = `Adicional de ${addLabel} ativo até seus ${idadeNinhoVazio} anos (quando o caçula completar 23 anos — Ninho Vazio automático).`;
      }
    }

    const sim = runClientFireSim({
      idadeAtual,
      idadeFire,
      expectativaVida,
      patrimonioInicial,
      aporteMensal,
      gastoBase,
      qtdFilhos,
      idadeCacula,
      regimeGasto: STATE.fireRegime,
      muMensalReal: cart.mu_mensal_real,
      volMensalReal: cart.vol_mensal_real,
      nSim: 800,
    });

    const ruinCls =
      sim.riscoRuina <= 0.05 ? "kpi-ok" : sim.riscoRuina <= 0.15 ? "kpi-warn" : "kpi-danger";

    document.getElementById("fire-kpi-cards").innerHTML = `
      <div class="kpi-card ${ruinCls}">
        <div class="kpi-label">Risco de Falência / Ruína</div>
        <div class="kpi-value">${fmtPct(sim.riscoRuina, 1)}</div>
        <div class="kpi-sub">Meta prudente: ≤ 5,0% até ${expectativaVida} anos</div>
      </div>
      <div class="kpi-card kpi-accent">
        <div class="kpi-label">Taxa Segura de Retirada (SWR)</div>
        <div class="kpi-value">${fmtPct(sim.swrAnual, 2)} a.a.</div>
        <div class="kpi-sub">Retirada inicial segura (≤ 5% ruína)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Renda Perpétua vs. Consumo Principal</div>
        <div class="kpi-value">${fmtBRL(sim.rendaPerpetua)}/m</div>
        <div class="kpi-sub">Consumindo principal: <strong>${fmtBRL(sim.rendaConsumoPrincipal)}/m</strong></div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Patrimônio Mediano aos ${idadeFire} anos</div>
        <div class="kpi-value">${fmtBRL(sim.patrimonioNoFire)}</div>
        <div class="kpi-sub">Gasto real no 1º ano FIRE: ${fmtBRL(sim.gastoInicioFire)}/m</div>
      </div>
    `;

    const shapes = [
      {
        type: "line",
        x0: idadeFire,
        x1: idadeFire,
        y0: 0,
        y1: 1,
        yref: "paper",
        line: { color: "#059669", width: 2, dash: "dot" },
      },
    ];
    const annotations = [
      {
        x: idadeFire,
        y: 1.02,
        yref: "paper",
        text: `FIRE (${idadeFire}a)`,
        showarrow: false,
        font: { size: 11, color: "#059669", weight: "bold" },
      },
    ];

    if (qtdFilhos > 0 && idadeCacula < 23) {
      const emptyNestAge = idadeAtual + (23 - idadeCacula);
      if (emptyNestAge > idadeAtual && emptyNestAge < expectativaVida) {
        shapes.push({
          type: "line",
          x0: emptyNestAge,
          x1: emptyNestAge,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: "#d97706", width: 1.5, dash: "dash" },
        });
        annotations.push({
          x: emptyNestAge,
          y: 0.34,
          yref: "paper",
          text: `Ninho Vazio (${emptyNestAge}a)`,
          showarrow: false,
          font: { size: 10, color: "#d97706" },
        });
      }
    }

    Plotly.newPlot(
      "chart-fire-sync",
      [
        {
          type: "scatter",
          mode: "lines",
          name: "Patrimônio P90",
          x: sim.idades,
          y: sim.p90,
          yaxis: "y",
          line: { color: "rgba(37,99,235,0.28)", width: 1 },
          hovertemplate: "Idade %{x}a<br>P90: R$ %{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: "Faixa P10–P90",
          x: sim.idades,
          y: sim.p10,
          yaxis: "y",
          fill: "tonexty",
          fillcolor: "rgba(37,99,235,0.14)",
          line: { color: "#dc2626", width: 1.5, dash: "dot" },
          hovertemplate: "Idade %{x}a<br>P10 (Estresse): R$ %{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: "Patrimônio Mediano (P50)",
          x: sim.idades,
          y: sim.p50,
          yaxis: "y",
          line: { color: "#1d4ed8", width: 3 },
          hovertemplate: "Idade %{x}a<br>Mediana: R$ %{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: STATE.fireRegime === "ciclo_vida" ? "Gasto Real (Ciclo de Vida)" : "Gasto Real (Fixo)",
          x: sim.idades,
          y: sim.gastosSelecionados,
          yaxis: "y2",
          line: { color: "#d97706", width: 3, shape: "hv" },
          fill: "tozeroy",
          fillcolor: "rgba(217,119,6,0.12)",
          hovertemplate: "Idade %{x}a<br>Gasto Mensal: R$ %{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: "Referência Gasto Fixo",
          x: sim.idades,
          y: sim.gastosFixos,
          yaxis: "y2",
          line: { color: "#64748b", width: 1.5, dash: "dash" },
          hovertemplate: "Idade %{x}a<br>Fixo: R$ %{y:,.0f}<extra></extra>",
        },
      ],
      getResponsivePlotlyLayout({
        margin: { l: 78, r: 22, t: 28, b: 48 },
        xaxis: { title: "Idade (Anos)", gridcolor: "#e2e8f0" },
        yaxis: {
          domain: [0.38, 1.0],
          title: "Patrimônio Real (R$)",
          tickprefix: "R$ ",
          gridcolor: "#e2e8f0",
        },
        yaxis2: {
          domain: [0.0, 0.3],
          title: "Gasto/Mês (R$)",
          tickprefix: "R$ ",
          gridcolor: "#e2e8f0",
          rangemode: "tozero",
        },
        shapes,
        annotations,
        legend: { orientation: "h", y: -0.15 },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
      }),
      getPlotlyConfig()
    );
  }

  // ---------------------------------------------------------------------------
  // Wiring de Eventos
  // ---------------------------------------------------------------------------
  function syncMiniTabs(containerId, activeVal, attrName = "port") {
    document.querySelectorAll(`#${containerId} .mini-tab`).forEach((btn) => {
      btn.classList.toggle("active", String(btn.dataset[attrName]) === String(activeVal));
    });
  }

  function renderTab3CustomBuilder() {
    renderCustomBuilderControls();
    updateCustomComparisonAndFrontier();
  }

  function setActiveTab(tabId) {
    STATE.activeTab = tabId;
    document.querySelectorAll(".tab-nav-btn").forEach((btn) => {
      const isAct = btn.dataset.tab === tabId;
      btn.classList.toggle("active", isAct);
      btn.setAttribute("aria-selected", isAct ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === tabId);
    });
    renderActiveTab();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function renderActiveTab() {
    updateRegimeBadges();
    updateImovelSummaryBanner();
    if (STATE.activeTab === "tab-1") renderArea1();
    else if (STATE.activeTab === "tab-2") renderArea2();
    else if (STATE.activeTab === "tab-3") renderTab3CustomBuilder();
    else if (STATE.activeTab === "tab-4") renderArea3();
    else if (STATE.activeTab === "tab-5") renderArea4();
  }

  function renderAllAreas() {
    renderActiveTab();
  }

  function bindEvents() {
    // Navegação das 5 Abas no mesmo index.html
    document.querySelectorAll(".tab-nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        setActiveTab(btn.dataset.tab);
      });
    });

    // Seletor Global Com Imóveis / Sem Imóveis
    document.querySelectorAll("[data-regime]").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.regime = btn.dataset.regime;
        document.querySelectorAll("[data-regime]").forEach((b) =>
          b.classList.toggle("active", b.dataset.regime === STATE.regime)
        );
        renderAllAreas();
      });
    });

    // Barra deslizante e atalhos de meses (Área 1)
    const slider = document.getElementById("months-slider");
    const maxMonths = STATE.data.series_mensais?.datas?.length || 120;
    slider.max = String(maxMonths);
    slider.value = String(maxMonths);
    STATE.monthsWindow = maxMonths;

    slider.addEventListener("input", () => {
      STATE.monthsWindow = parseInt(slider.value, 10) || maxMonths;
      syncMiniTabs("months-presets", STATE.monthsWindow, "months");
      renderArea1();
    });

    document.querySelectorAll("#months-presets .mini-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const m = Math.min(maxMonths, parseInt(btn.dataset.months, 10) || maxMonths);
        STATE.monthsWindow = m;
        slider.value = String(m);
        syncMiniTabs("months-presets", m, "months");
        renderArea1();
      });
    });

    // Inputs interativos do Imóvel (client-side)
    ["imovel-yield", "imovel-valorizacao", "imovel-vacancia", "imovel-ir", "imovel-vol"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.addEventListener("input", () => applyImovelInputsClientSide(false));
    });
    const resetImBtn = document.getElementById("btn-reset-imovel");
    if (resetImBtn) {
      resetImBtn.addEventListener("click", () => applyImovelInputsClientSide(true));
    }

    // Busca e filtro por classe na Tabela Área 1
    document.getElementById("asset-search-input").addEventListener("input", (e) => {
      STATE.searchQuery = e.target.value || "";
      renderAssetsTable();
    });

    document.querySelectorAll("#asset-scope-tabs .mini-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.assetScope = btn.dataset.scope;
        syncMiniTabs("asset-scope-tabs", STATE.assetScope, "scope");
        renderArea1();
      });
    });

    // Seletor do Índice de Otimização (sincronizado entre Aba 2, Aba 3 e Aba 4)
    document.querySelectorAll("[data-opt-index]").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.optIndex = btn.dataset.optIndex;
        syncMiniTabs("opt-index-tabs", STATE.optIndex, "optIndex");
        syncMiniTabs("opt-index-tabs-tab3", STATE.optIndex, "optIndex");
        syncMiniTabs("opt-index-tabs-tab4", STATE.optIndex, "optIndex");
        renderActiveTab();
      });
    });

    // Botões do Construtor "Monte Seu Portfólio"
    document.querySelectorAll("[data-copy-port]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.copyPort;
        const reg = getActiveRegimeData();
        const weights = getActiveCarteiras()[key].pesos;
        const next = {};
        reg.ativos_elegiveis.forEach((id) => {
          next[id] = Math.round((weights[id] || 0) * 1000) / 10;
        });
        STATE.customWeights = next;
        renderCustomBuilderControls();
        updateCustomComparisonAndFrontier();
      });
    });

    document.getElementById("btn-normalize-custom").addEventListener("click", () => {
      const elig = getActiveRegimeData().ativos_elegiveis;
      const sum = elig.reduce((acc, id) => acc + Math.max(0, Number(STATE.customWeights[id] || 0)), 0);
      if (sum > 0) {
        let running = 0;
        elig.forEach((id, idx) => {
          if (idx === elig.length - 1) {
            STATE.customWeights[id] = Math.max(0, Math.round((100 - running) * 10) / 10);
          } else {
            const norm = Math.round((Math.max(0, Number(STATE.customWeights[id] || 0)) / sum) * 1000) / 10;
            STATE.customWeights[id] = norm;
            running += norm;
          }
        });
        renderCustomBuilderControls();
        updateCustomComparisonAndFrontier();
      }
    });

    document.getElementById("btn-zero-custom").addEventListener("click", () => {
      const elig = getActiveRegimeData().ativos_elegiveis;
      elig.forEach((id) => (STATE.customWeights[id] = 0));
      renderCustomBuilderControls();
      updateCustomComparisonAndFrontier();
    });

    // Ordenação Tabela Área 1
    document.querySelectorAll("#assets-table thead th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.dataset.sort;
        if (STATE.sortCol === col) {
          STATE.sortAsc = !STATE.sortAsc;
        } else {
          STATE.sortCol = col;
          STATE.sortAsc = col === "nome" || col === "classe";
        }
        renderAssetsTable();
      });
    });

    // Tabs Área 2 e Valor da Tabela Prática
    document.querySelectorAll("#area2-portfolio-tabs .mini-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.area2Port = btn.dataset.port;
        syncMiniTabs("area2-portfolio-tabs", STATE.area2Port);
        renderArea2();
      });
    });

    document.getElementById("recipe-amount").addEventListener("input", (e) => {
      const val = parseFloat(e.target.value);
      if (Number.isFinite(val) && val > 0) {
        STATE.recipeAmount = val;
        renderArea2();
      }
    });

    // Tabs e Capital Área 3
    document.querySelectorAll("#area3-portfolio-tabs .mini-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.area3Port = btn.dataset.port;
        syncMiniTabs("area3-portfolio-tabs", STATE.area3Port);
        renderArea3();
      });
    });

    document.getElementById("mc-initial-capital").addEventListener("input", (e) => {
      const val = parseFloat(e.target.value);
      if (Number.isFinite(val) && val > 0) {
        STATE.mcInitialCapital = val;
        renderArea3();
      }
    });

    // Seletor Ciclo de Vida vs. Gasto Fixo (Área 4)
    document.querySelectorAll("[data-fire-regime]").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.fireRegime = btn.dataset.fireRegime;
        document.querySelectorAll("[data-fire-regime]").forEach((b) =>
          b.classList.toggle("active", b.dataset.fireRegime === STATE.fireRegime)
        );
        renderArea4();
      });
    });

    // Inputs interativos FIRE
    [
      "fire-portfolio",
      "fire-idade-atual",
      "fire-idade-alvo",
      "fire-expectativa",
      "fire-patrimonio",
      "fire-aporte",
      "fire-gasto-base",
      "fire-qtd-filhos",
      "fire-idade-cacula",
    ].forEach((id) => {
      const el = document.getElementById(id);
      el.addEventListener("input", renderArea4);
      el.addEventListener("change", renderArea4);
    });

    // Reajuste responsivo dos gráficos Plotly ao redimensionar ou girar o aparelho (debounce)
    let resizeTimer = null;
    let lastViewportWidth = window.innerWidth;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        const currentWidth = window.innerWidth;
        if (Math.abs(currentWidth - lastViewportWidth) >= 20) {
          lastViewportWidth = currentWidth;
          if (STATE.data) {
            renderActiveTab();
          }
        } else if (typeof Plotly !== "undefined" && Plotly.Plots) {
          document.querySelectorAll(".plot-box").forEach((el) => {
            if (el.data && el.offsetParent !== null) {
              Plotly.Plots.resize(el);
            }
          });
        }
      }, 220);
    });
  }

  async function init() {
    try {
      const rawData = await loadDashboardData();
      STATE.originalDataSnapshot = JSON.parse(JSON.stringify(rawData));
      STATE.data = rawData;

      // Sincroniza defaults do imóvel vindos do CSV
      const def = rawData.imovel_defaults;
      if (def) {
        document.getElementById("imovel-yield").value = (def.yield_aluguel_anual * 100).toFixed(1);
        document.getElementById("imovel-valorizacao").value = (def.valorizacao_anual_estimada * 100).toFixed(1);
        document.getElementById("imovel-vacancia").value = (def.vacancia_ou_custos_anual * 100).toFixed(1);
        document.getElementById("imovel-ir").value = (def.aliquota_ir * 100).toFixed(1);
        document.getElementById("imovel-vol").value = (def.volatilidade_estimada * 100).toFixed(1);
      }

      ensureCustomWeightsForRegime();
      bindEvents();
      renderMacroCards();
      renderFireEducationalSection();
      renderAllAreas();
    } catch (err) {
      const box = document.getElementById("load-error");
      box.textContent = err.message || String(err);
      box.classList.remove("hidden");
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
