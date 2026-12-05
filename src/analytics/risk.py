"""Métricas de risco intrínseco e complementar por ativo conforme GEMINI.md."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.analytics.returns import (
    annualize_return,
    compute_net_annual_return,
    compute_net_monthly_returns,
    compute_real_return_fisher,
)

RESUMO_METRICAS_COLUMNS: tuple[str, ...] = (
    "id_ativo",
    "nome",
    "classe",
    "meses_historico",
    "retorno_nominal_aa",
    "retorno_liquido_aa",
    "retorno_real_aa",
    "volatilidade_aa",
    "downside_deviation_aa",
    "max_drawdown",
    "tempo_recuperacao_meses",
    "var_95_mensal",
    "cvar_95_mensal",
    "risco_inflacionario_pct",
    "sharpe_ratio",
    "sortino_ratio",
    "liquidez_dias",
    "score_risco_0_100",
)


def compute_volatility_aa(r_mensal: pd.Series | np.ndarray) -> float:
    """volatilidade_aa = std(r_mensal) * sqrt(12)."""
    arr = np.asarray(r_mensal, dtype=float)
    if arr.size < 2:
        return 0.0
    return float(np.std(arr, ddof=1) * np.sqrt(12.0))


def compute_downside_deviation_aa(
    r_mensal: pd.Series | np.ndarray,
    cdi_mensal: pd.Series | np.ndarray,
) -> float:
    """downside_deviation_aa = sqrt(mean(minimum(r_mensal - cdi_mensal, 0)^2)) * sqrt(12)."""
    r = np.asarray(r_mensal, dtype=float)
    cdi = np.asarray(cdi_mensal, dtype=float)
    if r.size == 0 or r.size != cdi.size:
        raise ValueError("Séries de retorno e CDI devem ter o mesmo tamanho não vazio.")
    diff = np.minimum(r - cdi, 0.0)
    return float(np.sqrt(np.mean(diff**2)) * np.sqrt(12.0))


def compute_drawdown_stats(r_mensal: pd.Series | np.ndarray) -> tuple[float, int]:
    """Calcula max_drawdown e tempo_recuperacao_meses (maior sequência abaixo do pico)."""
    arr = np.asarray(r_mensal, dtype=float)
    if arr.size == 0:
        return 0.0, 0
    wealth = np.concatenate(([1.0], np.cumprod(1.0 + arr)))
    peaks = np.maximum.accumulate(wealth)
    drawdowns = (wealth / peaks) - 1.0
    max_dd = float(np.min(drawdowns))

    # Maior número de meses consecutivos abaixo do pico histórico anterior
    underwater = wealth[1:] < (peaks[1:] - 1e-12)
    max_run = 0
    current_run = 0
    for is_below in underwater:
        if is_below:
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            current_run = 0

    return max_dd, int(max_run)


def compute_var_cvar_95(r_mensal: pd.Series | np.ndarray) -> tuple[float, float]:
    """Calcula VaR 95% mensal (percentil 5%) e CVaR 95% mensal (média da cauda <= VaR)."""
    arr = np.asarray(r_mensal, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    var_95 = float(np.percentile(arr, 5.0))
    tail = arr[arr <= var_95]
    cvar_95 = float(np.mean(tail)) if tail.size > 0 else var_95
    return var_95, cvar_95


def compute_inflation_risk_pct(
    r_mensal_liquido: pd.Series | np.ndarray,
    ipca_mensal: pd.Series | np.ndarray,
) -> float:
    """Proporção de meses em que r_mensal_liquido < ipca_mensal."""
    r = np.asarray(r_mensal_liquido, dtype=float)
    ipca = np.asarray(ipca_mensal, dtype=float)
    if r.size == 0 or r.size != ipca.size:
        raise ValueError("Séries líquida e IPCA devem ter o mesmo tamanho não vazio.")
    return float(np.mean(r < ipca))


def compute_sharpe_ratio(
    retorno_liquido_aa: float,
    cdi_liquido_aa: float,
    volatilidade_aa: float,
) -> float:
    """sharpe_ratio = (retorno_liquido_aa - cdi_liquido_aa) / volatilidade_aa (0.0 se vol == 0)."""
    if volatilidade_aa <= 1e-12:
        return 0.0
    return float((retorno_liquido_aa - cdi_liquido_aa) / volatilidade_aa)


def compute_sortino_ratio(
    retorno_liquido_aa: float,
    cdi_liquido_aa: float,
    downside_deviation_aa: float,
) -> float:
    """sortino_ratio = (retorno_liquido_aa - cdi_liquido_aa) / downside_deviation_aa (0.0 se 0)."""
    if downside_deviation_aa <= 1e-12:
        return 0.0
    return float((retorno_liquido_aa - cdi_liquido_aa) / downside_deviation_aa)


def compute_lpm1_aa(
    r_mensal: pd.Series | np.ndarray,
    threshold_mensal: pd.Series | np.ndarray | float,
) -> float:
    """Lower Partial Moment de ordem 1 anualizado (Perda Média Abaixo do CDI — eixo de risco do Omega)."""
    r = np.asarray(r_mensal, dtype=float)
    thr = np.asarray(threshold_mensal, dtype=float)
    if r.size == 0:
        return 0.0
    shortfall = np.maximum(thr - r, 0.0)
    return float(np.mean(shortfall) * 12.0)


def compute_omega_ratio(
    r_mensal: pd.Series | np.ndarray,
    threshold_mensal: pd.Series | np.ndarray | float,
    max_cap: float = 10.0,
) -> float:
    """Índice Omega (Keating & Shadwick): soma(max(r - L, 0)) / soma(max(L - r, 0)).

    Usa toda a distribuição de retornos (incluindo assimetria e caudas pesadas).
    Retorna valor finito limitado a [0.0, max_cap] para sanidade numérica.
    """
    r = np.asarray(r_mensal, dtype=float)
    thr = np.asarray(threshold_mensal, dtype=float)
    if r.size == 0:
        return 0.0
    diff = r - thr
    gains = float(np.sum(np.maximum(diff, 0.0)))
    losses = float(np.sum(np.maximum(-diff, 0.0)))
    if losses <= 1e-12:
        return float(max_cap) if gains > 1e-12 else 1.0
    return float(min(gains / losses, max_cap))


def compute_beta(
    r_mensal: pd.Series | np.ndarray,
    benchmark_mensal: pd.Series | np.ndarray,
) -> float:
    """Beta de mercado em relação ao benchmark (ex.: BOVA11)."""
    r = np.asarray(r_mensal, dtype=float)
    b = np.asarray(benchmark_mensal, dtype=float)
    if r.size < 2 or r.size != b.size:
        return 0.0
    var_b = float(np.var(b, ddof=1))
    if var_b <= 1e-12:
        return 0.0
    cov_rb = float(np.cov(r, b, ddof=1)[0, 1])
    return float(cov_rb / var_b)


def compute_treynor_ratio(
    retorno_liquido_aa: float,
    cdi_liquido_aa: float,
    beta: float,
) -> float:
    """Índice de Treynor: (retorno_liquido_aa - cdi_liquido_aa) / beta (0.0 se |beta| < 0.05)."""
    if abs(beta) < 0.05:
        return 0.0
    return float((retorno_liquido_aa - cdi_liquido_aa) / beta)


def compute_modigliani_m2(
    sharpe_ratio: float,
    cdi_liquido_aa: float,
    benchmark_vol_aa: float,
) -> float:
    """Medida de Modigliani (M²): rf + Sharpe * vol_benchmark (retorno ajustado ao risco do mercado)."""
    if benchmark_vol_aa <= 1e-12:
        return float(cdi_liquido_aa)
    return float(cdi_liquido_aa + sharpe_ratio * benchmark_vol_aa)


def compute_asset_metrics(
    id_ativo: str,
    r_mensal_nominal: pd.Series,
    macro_mensal: pd.DataFrame,
    meta: dict[str, Any],
    ir_cdi_ref: float = 0.15,
    benchmark_mensal: pd.Series | None = None,
) -> dict[str, Any]:
    """Calcula todas as métricas de retorno, risco e eficiência (Omega, Sharpe, Sortino, Treynor, M²)."""
    common = r_mensal_nominal.index.intersection(macro_mensal.index)
    if len(common) < 2:
        raise ValueError(f"Ativo '{id_ativo}' tem menos de 2 meses alinhados com macro.")

    r_nom = r_mensal_nominal.loc[common].astype(float)
    cdi_m = macro_mensal.loc[common, "cdi"].astype(float)
    ipca_m = macro_mensal.loc[common, "ipca"].astype(float)

    aliquota_ir = float(meta["aliquota_ir"])
    liquidez_dias = int(meta["liquidez_dias"])

    r_liq = compute_net_monthly_returns(r_nom, aliquota_ir)
    cdi_liq_m = compute_net_monthly_returns(cdi_m, ir_cdi_ref)

    retorno_nominal_aa = annualize_return(r_nom)
    retorno_liquido_aa = compute_net_annual_return(retorno_nominal_aa, aliquota_ir)
    ipca_aa = annualize_return(ipca_m)
    retorno_real_aa = compute_real_return_fisher(retorno_liquido_aa, ipca_aa)

    cdi_aa = annualize_return(cdi_m)
    cdi_liquido_aa = compute_net_annual_return(cdi_aa, ir_cdi_ref)

    vol_aa = compute_volatility_aa(r_nom)
    downside_aa = compute_downside_deviation_aa(r_liq, cdi_liq_m)
    max_dd, tempo_rec = compute_drawdown_stats(r_nom)
    var_95, cvar_95 = compute_var_cvar_95(r_nom)
    risco_infl = compute_inflation_risk_pct(r_liq, ipca_m)
    sharpe = compute_sharpe_ratio(retorno_liquido_aa, cdi_liquido_aa, vol_aa)
    sortino = compute_sortino_ratio(retorno_liquido_aa, cdi_liquido_aa, downside_aa)
    omega = compute_omega_ratio(r_liq, cdi_liq_m)
    lpm1_aa = compute_lpm1_aa(r_liq, cdi_liq_m)

    beta = 0.0
    bench_vol_aa = 0.0
    if benchmark_mensal is not None and not benchmark_mensal.empty:
        common_b = r_nom.index.intersection(benchmark_mensal.index)
        if len(common_b) >= 2:
            b_slice = benchmark_mensal.loc[common_b].astype(float)
            beta = compute_beta(r_nom.loc[common_b], b_slice)
            bench_vol_aa = compute_volatility_aa(b_slice)
    treynor = compute_treynor_ratio(retorno_liquido_aa, cdi_liquido_aa, beta)
    modigliani_m2 = compute_modigliani_m2(sharpe, cdi_liquido_aa, bench_vol_aa)

    return {
        "id_ativo": id_ativo,
        "nome": str(meta["nome"]),
        "classe": str(meta["classe"]),
        "meses_historico": int(len(r_nom)),
        "retorno_nominal_aa": retorno_nominal_aa,
        "retorno_liquido_aa": retorno_liquido_aa,
        "retorno_real_aa": retorno_real_aa,
        "volatilidade_aa": vol_aa,
        "downside_deviation_aa": downside_aa,
        "max_drawdown": max_dd,
        "tempo_recuperacao_meses": tempo_rec,
        "var_95_mensal": var_95,
        "cvar_95_mensal": cvar_95,
        "risco_inflacionario_pct": risco_infl,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "omega_ratio": omega,
        "lpm1_aa": lpm1_aa,
        "beta_ibov": beta,
        "treynor_ratio": treynor,
        "modigliani_m2": modigliani_m2,
        "liquidez_dias": liquidez_dias,
        "aliquota_ir": aliquota_ir,
    }


def compute_all_assets_metrics(
    retornos_individuais: dict[str, pd.Series],
    macro_mensal: pd.DataFrame,
    ativos_meta: dict[str, dict[str, Any]],
    ir_cdi_ref: float = 0.15,
    include_extra_metrics: bool = False,
) -> pd.DataFrame:
    """Consolida métricas de todos os ativos e calcula score_risco_0_100 normalizado."""
    benchmark_s = retornos_individuais.get("BOVA11")
    rows = []
    for id_ativo, series in retornos_individuais.items():
        rows.append(
            compute_asset_metrics(
                id_ativo=id_ativo,
                r_mensal_nominal=series,
                macro_mensal=macro_mensal,
                meta=ativos_meta[id_ativo],
                ir_cdi_ref=ir_cdi_ref,
                benchmark_mensal=benchmark_s,
            )
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("Nenhum ativo disponível para cálculo de métricas.")

    # score_risco_0_100:
    # 40% volatilidade normalizada + 25% max drawdown normalizado
    # + 20% CVaR 95% normalizado + 15% penalidade de iliquidez (min(liquidez_dias / 180, 1.0))
    max_vol = float(df["volatilidade_aa"].max())
    vol_norm = df["volatilidade_aa"] / max_vol if max_vol > 1e-12 else 0.0

    abs_dd = df["max_drawdown"].abs()
    max_dd_val = float(abs_dd.max())
    dd_norm = abs_dd / max_dd_val if max_dd_val > 1e-12 else 0.0

    neg_cvar = (-df["cvar_95_mensal"]).clip(lower=0.0)
    max_cvar = float(neg_cvar.max())
    cvar_norm = neg_cvar / max_cvar if max_cvar > 1e-12 else 0.0

    iliq_pen = (df["liquidez_dias"].astype(float) / 180.0).clip(upper=1.0)

    df["score_risco_0_100"] = (
        100.0 * (0.40 * vol_norm + 0.25 * dd_norm + 0.20 * cvar_norm + 0.15 * iliq_pen)
    ).clip(0.0, 100.0)

    extra_cols = ("omega_ratio", "lpm1_aa", "beta_ibov", "treynor_ratio", "modigliani_m2")
    out_cols = list(RESUMO_METRICAS_COLUMNS) + (list(extra_cols) if include_extra_metrics else [])

    # Validação de sanidade matemática (zero NaN/Inf)
    numeric_cols = [c for c in out_cols if c not in ("id_ativo", "nome", "classe")]
    if not np.isfinite(df[numeric_cols].to_numpy(dtype=float)).all():
        raise ValueError("Métricas finais de ativos contêm NaN ou Inf.")

    return df[out_cols].reset_index(drop=True)
