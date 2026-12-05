"""Otimização de Portfólio (Fronteira Eficiente) nos regimes Com Imóveis vs. Sem Imóveis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.analytics.returns import (
    annualize_return,
    compute_monthly_real_returns,
    compute_net_annual_return,
    compute_net_monthly_returns,
    compute_real_return_fisher,
)
from src.analytics.risk import (
    compute_downside_deviation_aa,
    compute_drawdown_stats,
    compute_sharpe_ratio,
    compute_sortino_ratio,
    compute_var_cvar_95,
    compute_volatility_aa,
)


def _clean_weights(w: np.ndarray) -> np.ndarray:
    """Remove ruído numérico negativo e normaliza pesos para soma exata = 1.0."""
    w_clean = np.where(w < 1e-8, 0.0, w)
    total = float(np.sum(w_clean))
    if total <= 0.0:
        return np.ones_like(w_clean) / len(w_clean)
    return w_clean / total


def build_net_real_returns_matrix(
    retornos_alinhados: pd.DataFrame,
    macro_mensal: pd.DataFrame,
    ativos_meta: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Converte a matriz alinhada de retornos nominais em retornos mensais reais líquidos."""
    common = retornos_alinhados.index.intersection(macro_mensal.index)
    ipca_m = macro_mensal.loc[common, "ipca"]
    cols: dict[str, pd.Series] = {}
    for id_ativo in retornos_alinhados.columns:
        ir = float(ativos_meta[id_ativo]["aliquota_ir"])
        r_liq = compute_net_monthly_returns(retornos_alinhados.loc[common, id_ativo], ir)
        cols[id_ativo] = compute_monthly_real_returns(r_liq, ipca_m)
    df = pd.DataFrame(cols, index=common)
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Matriz de retornos reais líquidos contém NaN ou Inf.")
    return df


def _safe_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    corr = df.corr()
    corr = corr.fillna(0.0)
    vals = corr.to_numpy(dtype=float).copy()
    np.fill_diagonal(vals, 1.0)
    vals = np.clip(vals, -1.0, 1.0)
    out = pd.DataFrame(vals, index=df.columns, columns=df.columns)
    if not np.isfinite(out.to_numpy(dtype=float)).all():
        raise ValueError("Matriz de correlação contém NaN ou Inf.")
    return out


def _solve_min_variance(cov_ann: np.ndarray, target_return: float | None = None, mu_ann: np.ndarray | None = None) -> np.ndarray:
    n = cov_ann.shape[0]
    reg_cov = cov_ann + np.eye(n) * 1e-9
    x0 = np.ones(n, dtype=float) / n
    bounds = [(0.0, 1.0)] * n
    constraints: list[dict[str, Any]] = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if target_return is not None and mu_ann is not None:
        constraints.append({"type": "eq", "fun": lambda w: float(np.dot(w, mu_ann) - target_return)})

    def obj(w: np.ndarray) -> float:
        return float(w @ reg_cov @ w)

    def jac(w: np.ndarray) -> np.ndarray:
        return 2.0 * (reg_cov @ w)

    res = minimize(
        obj,
        x0,
        method="SLSQP",
        jac=jac,
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if res.success and np.isfinite(res.x).all():
        return _clean_weights(res.x)
    # Fallback determinístico por aproximação se target_return estiver na borda extrema
    if target_return is not None and mu_ann is not None:
        idx_max = int(np.argmax(mu_ann))
        w = np.zeros(n, dtype=float)
        w[idx_max] = 1.0
        return w
    return x0


def _solve_max_sharpe(mu_ann: np.ndarray, cov_ann: np.ndarray, rf_real: float) -> np.ndarray:
    n = len(mu_ann)
    reg_cov = cov_ann + np.eye(n) * 1e-9
    bounds = [(0.0, 1.0)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def neg_sharpe(w: np.ndarray) -> float:
        ret = float(np.dot(w, mu_ann))
        vol = float(np.sqrt(max(w @ reg_cov @ w, 1e-12)))
        return -(ret - rf_real) / vol

    best_w = np.ones(n, dtype=float) / n
    best_val = neg_sharpe(best_w)

    # Multi-start determinístico: igualmente ponderado, mínima variância e vértices de maior retorno
    starts = [best_w, _solve_min_variance(cov_ann)]
    top_idx = np.argsort(mu_ann)[::-1][: min(3, n)]
    for idx in top_idx:
        v = np.zeros(n, dtype=float)
        v[idx] = 0.8
        v += 0.2 / n
        starts.append(v)

    for x0 in starts:
        res = minimize(
            neg_sharpe,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if res.success and np.isfinite(res.x).all():
            w_cand = _clean_weights(res.x)
            val = neg_sharpe(w_cand)
            if val < best_val:
                best_val = val
                best_w = w_cand

    return _clean_weights(best_w)


def _compute_portfolio_stats(
    weights_sub: np.ndarray,
    eligible_ids: list[str],
    all_ids: list[str],
    real_returns_sub: pd.DataFrame,
    cdi_real_m: pd.Series,
    rf_real_aa: float,
    cov_ann_sub: np.ndarray,
) -> dict[str, Any]:
    port_m = pd.Series(
        real_returns_sub.to_numpy(dtype=float) @ weights_sub,
        index=real_returns_sub.index,
    )
    ret_real_aa = annualize_return(port_m)
    vol_aa = compute_volatility_aa(port_m)
    downside_aa = compute_downside_deviation_aa(port_m, cdi_real_m)
    max_dd, tempo_rec = compute_drawdown_stats(port_m)
    var_95, cvar_95 = compute_var_cvar_95(port_m)
    sharpe = compute_sharpe_ratio(ret_real_aa, rf_real_aa, vol_aa)
    sortino = compute_sortino_ratio(ret_real_aa, rf_real_aa, downside_aa)

    # Contribuição Marginal de Risco (MCR) e Percentual (PCR)
    port_var_ann = float(max(weights_sub @ cov_ann_sub @ weights_sub, 0.0))
    port_vol_cov = float(np.sqrt(port_var_ann))
    if port_vol_cov > 1e-12:
        mcr_sub = (cov_ann_sub @ weights_sub) / port_vol_cov
        rc_sub = weights_sub * mcr_sub
        pcr_sub = rc_sub / port_vol_cov
    else:
        mcr_sub = np.zeros_like(weights_sub)
        pcr_sub = np.zeros_like(weights_sub)

    full_weights: dict[str, float] = {aid: 0.0 for aid in all_ids}
    full_mcr: dict[str, float] = {aid: 0.0 for aid in all_ids}
    full_pcr: dict[str, float] = {aid: 0.0 for aid in all_ids}

    for idx, aid in enumerate(eligible_ids):
        full_weights[aid] = float(weights_sub[idx])
        full_mcr[aid] = float(mcr_sub[idx])
        full_pcr[aid] = float(pcr_sub[idx])

    return {
        "pesos": full_weights,
        "retorno_real_aa": float(ret_real_aa),
        "volatilidade_aa": float(vol_aa),
        "downside_deviation_aa": float(downside_aa),
        "sharpe_ratio": float(sharpe),
        "sortino_ratio": float(sortino),
        "max_drawdown": float(max_dd),
        "tempo_recuperacao_meses": int(tempo_rec),
        "var_95_mensal": float(var_95),
        "cvar_95_mensal": float(cvar_95),
        "mu_mensal_real": float(port_m.mean()),
        "vol_mensal_real": float(port_m.std(ddof=1)) if len(port_m) > 1 else 0.0,
        "contribuicao_marginal_risco": full_mcr,
        "contribuicao_percentual_risco": full_pcr,
    }


def optimize_regime(
    real_returns_aligned: pd.DataFrame,
    macro_mensal: pd.DataFrame,
    ativos_meta: dict[str, dict[str, Any]],
    include_real_estate: bool,
    n_frontier_points: int = 25,
    ir_cdi_ref: float = 0.15,
) -> dict[str, Any]:
    """Executa otimização de Markowitz para um regime ('com_imoveis' ou 'sem_imoveis')."""
    all_ids = list(real_returns_aligned.columns)
    if include_real_estate:
        eligible_ids = list(all_ids)
    else:
        eligible_ids = [
            aid for aid in all_ids if ativos_meta[aid]["classe"] != "IMOVEL"
        ]

    if len(eligible_ids) < 2:
        raise ValueError("São necessários ao menos 2 ativos elegíveis para otimização de portfólio.")

    sub_df = real_returns_aligned[eligible_ids]
    common = sub_df.index.intersection(macro_mensal.index)
    sub_df = sub_df.loc[common]

    cdi_m = macro_mensal.loc[common, "cdi"]
    ipca_m = macro_mensal.loc[common, "ipca"]
    cdi_liq_m = compute_net_monthly_returns(cdi_m, ir_cdi_ref)
    cdi_real_m = compute_monthly_real_returns(cdi_liq_m, ipca_m)
    rf_real_aa = compute_real_return_fisher(
        compute_net_annual_return(annualize_return(cdi_m), ir_cdi_ref),
        annualize_return(ipca_m),
    )

    mu_mensal = sub_df.mean(axis=0).to_numpy(dtype=float)
    mu_ann = (1.0 + mu_mensal) ** 12.0 - 1.0
    cov_mensal = sub_df.cov(ddof=1).to_numpy(dtype=float)
    cov_ann = cov_mensal * 12.0

    if not (np.isfinite(mu_ann).all() and np.isfinite(cov_ann).all()):
        raise ValueError("Vetor de retornos esperados ou matriz de covariância contém NaN/Inf.")

    # 1. Carteira Conservadora (Mínima Variância)
    w_min_var = _solve_min_variance(cov_ann)
    ret_min_var = float(np.dot(w_min_var, mu_ann))

    # 2. Carteira Equilibrada (Máximo Sharpe)
    w_max_sharpe = _solve_max_sharpe(mu_ann, cov_ann, rf_real_aa)
    ret_max_sharpe = float(np.dot(w_max_sharpe, mu_ann))

    # 3. Carteira Arrojada (ponto superior da fronteira eficiente)
    ret_max = float(np.max(mu_ann))
    ret_arrojada_target = ret_max_sharpe + 0.65 * max(ret_max - ret_max_sharpe, 0.0)
    if ret_max - ret_min_var > 1e-6:
        w_arrojada = _solve_min_variance(cov_ann, target_return=ret_arrojada_target, mu_ann=mu_ann)
    else:
        w_arrojada = w_max_sharpe.copy()

    # Fronteira Eficiente
    frontier_points: list[dict[str, Any]] = []
    if ret_max - ret_min_var > 1e-6:
        targets = np.linspace(ret_min_var, ret_max, n_frontier_points)
    else:
        targets = np.array([ret_min_var])

    for target in targets:
        w_pt = _solve_min_variance(cov_ann, target_return=float(target), mu_ann=mu_ann)
        vol_pt = float(np.sqrt(max(w_pt @ cov_ann @ w_pt, 0.0)))
        ret_pt = float(np.dot(w_pt, mu_ann))
        sharpe_pt = compute_sharpe_ratio(ret_pt, rf_real_aa, vol_pt)
        weights_dict = {aid: 0.0 for aid in all_ids}
        for i, aid in enumerate(eligible_ids):
            weights_dict[aid] = float(w_pt[i])
        frontier_points.append(
            {
                "retorno_real_aa": ret_pt,
                "volatilidade_aa": vol_pt,
                "sharpe_ratio": sharpe_pt,
                "pesos": weights_dict,
            }
        )

    carteiras = {
        "conservadora": _compute_portfolio_stats(
            w_min_var, eligible_ids, all_ids, sub_df, cdi_real_m, rf_real_aa, cov_ann
        ),
        "equilibrada": _compute_portfolio_stats(
            w_max_sharpe, eligible_ids, all_ids, sub_df, cdi_real_m, rf_real_aa, cov_ann
        ),
        "arrojada": _compute_portfolio_stats(
            w_arrojada, eligible_ids, all_ids, sub_df, cdi_real_m, rf_real_aa, cov_ann
        ),
    }

    # Validação obrigatória de pesos (Seção 6 do GEMINI.md)
    for nome_cart, cart in carteiras.items():
        pesos = cart["pesos"]
        soma = sum(pesos.values())
        if abs(soma - 1.0) >= 1e-6:
            raise ValueError(f"Soma de pesos inválida na carteira '{nome_cart}': {soma}")
        if any(v < 0.0 for v in pesos.values()):
            raise ValueError(f"Peso negativo detectado na carteira '{nome_cart}'.")
        if not include_real_estate:
            for aid, w_val in pesos.items():
                if ativos_meta[aid]["classe"] == "IMOVEL" and w_val != 0.0:
                    raise ValueError(
                        f"Ativo IMOVEL '{aid}' recebeu peso {w_val} no cenário Sem Imóveis."
                    )

    corr_df = _safe_correlation_matrix(sub_df)

    return {
        "regime": "com_imoveis" if include_real_estate else "sem_imoveis",
        "ativos_elegiveis": eligible_ids,
        "rf_real_aa": float(rf_real_aa),
        "carteiras": carteiras,
        "fronteira_eficiente": frontier_points,
        "matriz_correlacao": {
            "ativos": list(corr_df.columns),
            "valores": corr_df.to_numpy(dtype=float).tolist(),
        },
    }


def optimize_both_regimes(
    retornos_alinhados: pd.DataFrame,
    macro_mensal: pd.DataFrame,
    ativos_meta: dict[str, dict[str, Any]],
    n_frontier_points: int = 25,
    ir_cdi_ref: float = 0.15,
) -> dict[str, Any]:
    """Executa otimização completa nos dois regimes: Com Imóveis e Sem Imóveis."""
    real_matrix = build_net_real_returns_matrix(retornos_alinhados, macro_mensal, ativos_meta)
    return {
        "real_returns_matrix": real_matrix,
        "com_imoveis": optimize_regime(
            real_returns_aligned=real_matrix,
            macro_mensal=macro_mensal,
            ativos_meta=ativos_meta,
            include_real_estate=True,
            n_frontier_points=n_frontier_points,
            ir_cdi_ref=ir_cdi_ref,
        ),
        "sem_imoveis": optimize_regime(
            real_returns_aligned=real_matrix,
            macro_mensal=macro_mensal,
            ativos_meta=ativos_meta,
            include_real_estate=False,
            n_frontier_points=n_frontier_points,
            ir_cdi_ref=ir_cdi_ref,
        ),
    }
