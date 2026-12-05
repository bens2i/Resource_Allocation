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
    compute_beta,
    compute_downside_deviation_aa,
    compute_drawdown_stats,
    compute_lpm1_aa,
    compute_modigliani_m2,
    compute_omega_ratio,
    compute_sharpe_ratio,
    compute_sortino_ratio,
    compute_treynor_ratio,
    compute_var_cvar_95,
    compute_volatility_aa,
)


def _clean_weights(w: np.ndarray) -> np.ndarray:
    """Remove ruído numérico negativo e normaliza pesos para soma exata = 1.0."""
    w_clean = np.where(w < 1e-6, 0.0, w)
    total = float(np.sum(w_clean))
    if total <= 0.0:
        return np.ones_like(w_clean) / len(w_clean)
    return w_clean / total


def _project_psd(mat: np.ndarray, min_eig: float = 1e-8) -> np.ndarray:
    """Projeta matriz simétrica para a matriz semidefinida positiva mais próxima."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals_clipped = np.maximum(eigvals, min_eig)
    psd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T
    return 0.5 * (psd + psd.T)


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


def build_full_real_returns_panel(
    retornos_individuais: dict[str, pd.Series],
    macro_mensal: pd.DataFrame,
    ativos_meta: dict[str, dict[str, Any]],
    asset_order: list[str],
) -> pd.DataFrame:
    """Constrói painel de retornos reais líquidos preservando até 120 meses por ativo."""
    cols: dict[str, pd.Series] = {}
    for aid in asset_order:
        s = retornos_individuais[aid]
        common = s.index.intersection(macro_mensal.index)
        ir = float(ativos_meta[aid]["aliquota_ir"])
        r_liq = compute_net_monthly_returns(s.loc[common], ir)
        cols[aid] = compute_monthly_real_returns(r_liq, macro_mensal.loc[common, "ipca"])
    panel = pd.DataFrame(cols, index=macro_mensal.index)
    return panel


def _safe_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    corr = df.corr(min_periods=12)
    corr = corr.fillna(0.0)
    vals = corr.to_numpy(dtype=float).copy()
    np.fill_diagonal(vals, 1.0)
    vals = np.clip(vals, -1.0, 1.0)
    out = pd.DataFrame(vals, index=df.columns, columns=df.columns)
    if not np.isfinite(out.to_numpy(dtype=float)).all():
        raise ValueError("Matriz de correlação contém NaN ou Inf.")
    return out


def _safe_pairwise_covariance(df: pd.DataFrame) -> np.ndarray:
    """Calcula covariância mensal par-a-par preservando janela máxima de cada par + PSD."""
    cov_df = df.cov(min_periods=12).fillna(0.0)
    cov_raw = cov_df.to_numpy(dtype=float, copy=True)
    # Garante variância individual correta na diagonal
    for i, col in enumerate(df.columns):
        s = df[col].dropna()
        cov_raw[i, i] = float(s.var(ddof=1)) if len(s) > 1 else 1e-8
    return _project_psd(cov_raw, min_eig=1e-9)


def _solve_min_variance(
    cov_ann: np.ndarray,
    target_return: float | None = None,
    mu_ann: np.ndarray | None = None,
    max_weight: float = 1.0,
) -> np.ndarray:
    n = cov_ann.shape[0]
    cap = max(max_weight, 1.0 / n + 1e-6)
    reg_cov = cov_ann + np.eye(n) * 1e-9
    x0 = np.ones(n, dtype=float) / n
    bounds = [(0.0, cap)] * n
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
        options={"ftol": 1e-12, "maxiter": 600},
    )
    if res.success and np.isfinite(res.x).all():
        return _clean_weights(res.x)

    # Fallback: minimiza desvio do retorno alvo sob restrição de teto
    if target_return is not None and mu_ann is not None:
        order = np.argsort(mu_ann)[::-1]
        w = np.zeros(n, dtype=float)
        rem = 1.0
        for idx in order:
            alloc = min(cap, rem)
            w[idx] = alloc
            rem -= alloc
            if rem <= 1e-9:
                break
        return _clean_weights(w)
    return x0


def _solve_max_sharpe(
    mu_ann: np.ndarray,
    cov_ann: np.ndarray,
    rf_real: float,
    max_weight: float = 1.0,
) -> np.ndarray:
    n = len(mu_ann)
    cap = max(max_weight, 1.0 / n + 1e-6)
    reg_cov = cov_ann + np.eye(n) * 1e-9
    bounds = [(0.0, cap)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def neg_sharpe(w: np.ndarray) -> float:
        ret = float(np.dot(w, mu_ann))
        vol = float(np.sqrt(max(w @ reg_cov @ w, 1e-12)))
        return -(ret - rf_real) / vol

    best_w = np.ones(n, dtype=float) / n
    best_val = neg_sharpe(best_w)

    starts = [best_w, _solve_min_variance(cov_ann, max_weight=cap)]
    top_idx = np.argsort(mu_ann)[::-1][: min(4, n)]
    for idx in top_idx:
        v = np.full(n, (1.0 - min(cap, 0.5)) / max(n - 1, 1), dtype=float)
        v[idx] = min(cap, 0.5)
        v = v / np.sum(v)
        starts.append(v)

    for x0 in starts:
        res = minimize(
            neg_sharpe,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 600},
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
    real_returns_aligned_sub: pd.DataFrame,
    mu_mensal_sub: np.ndarray,
    cov_mensal_sub: np.ndarray,
    cdi_real_m: pd.Series,
    rf_real_aa: float,
) -> dict[str, Any]:
    cov_ann_sub = cov_mensal_sub * 12.0
    mu_p_m = float(np.dot(weights_sub, mu_mensal_sub))
    var_p_m = float(max(weights_sub @ cov_mensal_sub @ weights_sub, 0.0))
    vol_p_m = float(np.sqrt(var_p_m))
    vol_ann = float(np.sqrt(max(weights_sub @ cov_ann_sub @ weights_sub, 0.0)))
    # Retorno composto anualizado consistente com a janela completa de 10 anos
    ret_real_aa = float((1.0 + mu_p_m) ** 12.0 - 1.0)

    # Série histórica realizada na interseção para drawdown, VaR, CVaR, downside, Omega, Treynor e M²
    port_m = pd.Series(
        real_returns_aligned_sub.to_numpy(dtype=float) @ weights_sub,
        index=real_returns_aligned_sub.index,
    )
    downside_aa = compute_downside_deviation_aa(port_m, cdi_real_m)
    max_dd, tempo_rec = compute_drawdown_stats(port_m)
    var_95, cvar_95 = compute_var_cvar_95(port_m)
    sharpe = compute_sharpe_ratio(ret_real_aa, rf_real_aa, vol_ann)
    sortino = compute_sortino_ratio(ret_real_aa, rf_real_aa, downside_aa)
    omega = compute_omega_ratio(port_m, cdi_real_m)
    lpm1_aa = compute_lpm1_aa(port_m, cdi_real_m)

    beta = 0.0
    bench_vol_aa = 0.0
    if "BOVA11" in real_returns_aligned_sub.columns:
        b_s = real_returns_aligned_sub["BOVA11"].astype(float)
        beta = compute_beta(port_m, b_s)
        bench_vol_aa = compute_volatility_aa(b_s)
    treynor = compute_treynor_ratio(ret_real_aa, rf_real_aa, beta)
    modigliani_m2 = compute_modigliani_m2(sharpe, rf_real_aa, bench_vol_aa)

    # Contribuição Marginal de Risco (MCR) e Percentual (PCR)
    if vol_ann > 1e-12:
        mcr_sub = (cov_ann_sub @ weights_sub) / vol_ann
        rc_sub = weights_sub * mcr_sub
        pcr_sub = rc_sub / vol_ann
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
        "volatilidade_aa": float(vol_ann),
        "downside_deviation_aa": float(downside_aa),
        "lpm1_aa": float(lpm1_aa),
        "omega_ratio": float(omega),
        "sharpe_ratio": float(sharpe),
        "sortino_ratio": float(sortino),
        "beta_ibov": float(beta),
        "treynor_ratio": float(treynor),
        "modigliani_m2": float(modigliani_m2),
        "max_drawdown": float(max_dd),
        "tempo_recuperacao_meses": int(tempo_rec),
        "var_95_mensal": float(var_95),
        "cvar_95_mensal": float(cvar_95),
        "mu_mensal_real": float(mu_p_m),
        "vol_mensal_real": float(vol_p_m),
        "contribuicao_marginal_risco": full_mcr,
        "contribuicao_percentual_risco": full_pcr,
    }


PRIVATE_CREDIT_CAP: float = 0.20  # Teto máximo total para Crédito Privado (CDB/LCI/LCA)

TARGET_VOL_PROFILES: dict[str, dict[str, float]] = {
    "conservadora": {"min_vol": 0.0, "target_vol": 0.025, "max_single": 0.65},
    "equilibrada": {"min_vol": 0.048, "target_vol": 0.068, "max_single": 0.45},
    "arrojada": {"min_vol": 0.095, "target_vol": 0.130, "max_single": 0.65},
}

OPTIMIZATION_CRITERIA_META: dict[str, dict[str, str]] = {
    "omega": {
        "titulo": "Índice Omega (Ω)",
        "quando_usar": "Melhor critério geral: considera toda a distribuição real de retornos (assimetria e quedas extremas de crise), sem assumir curva normal simétrica. Ideal para evitar ativos com 'caudas pesadas' de prejuízo.",
    },
    "sharpe": {
        "titulo": "Índice de Sharpe",
        "quando_usar": "Clássico de Markowitz: maximiza o retorno acima do CDI por unidade de volatilidade total. Ótimo para comparações padronizadas quando a oscilação simétrica resume bem o risco.",
    },
    "sortino": {
        "titulo": "Índice de Sortino",
        "quando_usar": "Foco exclusivo em risco de queda: não penaliza fortes altas (volatilidade boa), punindo apenas meses abaixo do CDI. Ideal para quem tolera oscilações positivas em busca de upside assimétrico.",
    },
    "treynor": {
        "titulo": "Índice de Treynor",
        "quando_usar": "Foco em risco sistêmico de bolsa (Beta vs. Ibovespa): privilegia ativos que entregam retorno real com baixa dependência do ciclo da bolsa brasileira (forte diversificação macro/cambial).",
    },
    "modigliani": {
        "titulo": "Medida de Modigliani (M²)",
        "quando_usar": "Expressa o Sharpe diretamente em % ao ano ajustado à volatilidade do Ibovespa. Matematicamente possui o mesmo ótimo do Sharpe (transformação linear positiva), facilitando a leitura direta contra a bolsa.",
    },
}


def _solve_banded_criterion(
    criterion: str,
    mu_ann: np.ndarray,
    cov_ann: np.ndarray,
    rf_real_aa: float,
    real_returns_aligned_sub: pd.DataFrame,
    cdi_real_m: pd.Series,
    beta_vec: np.ndarray,
    min_vol: float,
    max_vol: float,
    private_credit_idx: list[int],
    private_credit_cap: float = PRIVATE_CREDIT_CAP,
    max_single_weight: float = 0.60,
    fast_mode: bool = False,
    warm_start: np.ndarray | None = None,
) -> np.ndarray:
    """Otimiza pesos para um critério (omega, sharpe, sortino, treynor, modigliani) numa faixa de vol."""
    n = len(mu_ann)
    cap = max(max_single_weight, 1.0 / n + 1e-6)
    reg_cov = cov_ann + np.eye(n) * 1e-9
    bounds = [(0.0, cap)] * n

    non_priv_count = n - len(private_credit_idx)
    apply_priv_cap = (
        len(private_credit_idx) > 0
        and non_priv_count >= 1
        and (non_priv_count * cap + private_credit_cap >= 1.0 - 1e-6)
    )

    R_mat = real_returns_aligned_sub.to_numpy(dtype=float)
    cdi_arr = cdi_real_m.to_numpy(dtype=float)

    def _port_vol(w: np.ndarray) -> float:
        return float(np.sqrt(max(w @ reg_cov @ w, 0.0)))

    # Verifica limites factíveis de volatilidade
    base_constraints: list[dict[str, Any]] = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if apply_priv_cap:
        base_constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: private_credit_cap - float(np.sum(w[private_credit_idx])),
            }
        )

    res_mv = minimize(
        lambda w: float(w @ reg_cov @ w),
        np.ones(n, dtype=float) / n,
        method="SLSQP",
        bounds=bounds,
        constraints=base_constraints,
        options={"ftol": 1e-12, "maxiter": 400},
    )
    x_mv = _clean_weights(res_mv.x) if res_mv.success and np.isfinite(res_mv.x).all() else np.ones(n) / n
    mv_vol = _port_vol(x_mv)

    # Ponto de retorno máximo sob teto de vol
    x_anchor_maxret = _solve_target_volatility(
        mu_ann=mu_ann,
        cov_ann=cov_ann,
        target_vol=max_vol,
        private_credit_idx=private_credit_idx,
        private_credit_cap=private_credit_cap,
        max_single_weight=max_single_weight,
    )
    max_feasible_vol = _port_vol(x_anchor_maxret)
    eff_min_vol = min(min_vol, max_feasible_vol * 0.92) if min_vol > mv_vol else 0.0

    constraints = list(base_constraints) + [
        {"type": "ineq", "fun": lambda w: (max_vol**2) - float(w @ reg_cov @ w)},
    ]
    if eff_min_vol > 1e-4:
        constraints.append(
            {"type": "ineq", "fun": lambda w: float(w @ reg_cov @ w) - (eff_min_vol**2)}
        )

    def objective(w: np.ndarray) -> float:
        ret = float(np.dot(w, mu_ann))
        vol = max(_port_vol(w), 1e-6)
        if criterion in ("sharpe", "modigliani"):
            return -((ret - rf_real_aa) / vol)
        if criterion == "omega":
            # Smooth Omega sobre retornos mensais reais históricos vs CDI real mensal
            # Combina Omega empírico + pequeno prêmio de retorno de longo prazo (20a) para desempate
            diff = (R_mat @ w) - cdi_arr
            eps = 1e-4
            gains = float(np.sum(0.5 * (diff + np.sqrt(diff * diff + eps * eps))))
            losses = float(np.sum(0.5 * (-diff + np.sqrt(diff * diff + eps * eps))))
            omega_val = min(gains / max(losses, 1e-6), 12.0)
            return -(omega_val + 2.5 * (ret - rf_real_aa))
        if criterion == "sortino":
            diff = (R_mat @ w) - cdi_arr
            eps = 1e-5
            neg = 0.5 * (-diff + np.sqrt(diff * diff + eps * eps))
            downside = float(np.sqrt(np.mean(neg * neg)) * np.sqrt(12.0))
            return -((ret - rf_real_aa) / max(downside, 1e-4))
        if criterion == "treynor":
            port_beta = float(np.dot(w, beta_vec))
            # Penaliza excesso de exposição ao beta do Ibovespa mantendo foco em retorno real
            denom = max(abs(port_beta), 0.12)
            return -((ret - rf_real_aa) / denom)
        return -ret

    # Multi-start determinístico dentro da faixa de volatilidade (enxuto em fast_mode para fronteira)
    if fast_mode:
        starts = [x_anchor_maxret]
        if warm_start is not None:
            starts.insert(0, warm_start)
        max_iter_slsqp = 120
    else:
        starts = [x_anchor_maxret, x_mv]
        top_idx = np.argsort(mu_ann)[::-1][: min(3, n)]
        for idx in top_idx:
            for alpha in (0.40, 0.75):
                cand = (1.0 - alpha) * x_mv
                cand[idx] += alpha
                cand = np.minimum(cand, cap)
                if apply_priv_cap:
                    p_sum = float(np.sum(cand[private_credit_idx]))
                    if p_sum > private_credit_cap:
                        cand[private_credit_idx] *= private_credit_cap / p_sum
                s = float(np.sum(cand))
                if s > 0:
                    starts.append(cand / s)
        max_iter_slsqp = 250

    best_w = x_anchor_maxret
    best_obj = objective(best_w)

    for x0 in starts:
        res = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-8, "maxiter": max_iter_slsqp},
        )
        if res.success and np.isfinite(res.x).all():
            w_cand = _clean_weights(res.x)
            vol_cand = _port_vol(w_cand)
            priv_cand = float(np.sum(w_cand[private_credit_idx])) if apply_priv_cap else 0.0
            if (
                vol_cand <= max_vol + 3e-3
                and vol_cand >= max(eff_min_vol - 3e-3, 0.0)
                and (not apply_priv_cap or priv_cand <= private_credit_cap + 2e-3)
            ):
                val = objective(w_cand)
                if val < best_obj:
                    best_obj = val
                    best_w = w_cand

    return _clean_weights(best_w)


def _solve_target_volatility(
    mu_ann: np.ndarray,
    cov_ann: np.ndarray,
    target_vol: float,
    private_credit_idx: list[int],
    private_credit_cap: float = PRIVATE_CREDIT_CAP,
    max_single_weight: float = 0.60,
) -> np.ndarray:
    """Maximiza o retorno real esperado sujeito a volatilidade <= target_vol e teto de crédito privado."""
    n = len(mu_ann)
    cap = max(max_single_weight, 1.0 / n + 1e-6)
    reg_cov = cov_ann + np.eye(n) * 1e-9
    bounds = [(0.0, cap)] * n

    # Verifica se existe ao menos um ativo fora de crédito privado; senão relaxa teto
    non_priv_count = n - len(private_credit_idx)
    apply_priv_cap = len(private_credit_idx) > 0 and non_priv_count >= 1 and (non_priv_count * cap + private_credit_cap >= 1.0 - 1e-6)

    constraints: list[dict[str, Any]] = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        {
            "type": "ineq",
            "fun": lambda w: (target_vol**2) - float(w @ reg_cov @ w),
        },
    ]
    if apply_priv_cap:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: private_credit_cap - float(np.sum(w[private_credit_idx])),
            }
        )

    def neg_return(w: np.ndarray) -> float:
        return -float(np.dot(w, mu_ann))

    def neg_return_jac(w: np.ndarray) -> np.ndarray:
        return -mu_ann

    # Multi-start determinístico (inclui mínima variância respeitando teto de crédito privado)
    min_var_constraints: list[dict[str, Any]] = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if apply_priv_cap:
        min_var_constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: private_credit_cap - float(np.sum(w[private_credit_idx])),
            }
        )
    res_mv = minimize(
        lambda w: float(w @ reg_cov @ w),
        np.ones(n, dtype=float) / n,
        method="SLSQP",
        bounds=bounds,
        constraints=min_var_constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    x_mv = _clean_weights(res_mv.x) if res_mv.success and np.isfinite(res_mv.x).all() else np.ones(n) / n

    # Se até a mínima variância já excede target_vol, retorna a mínima variância respeitando o teto
    mv_vol = float(np.sqrt(max(x_mv @ reg_cov @ x_mv, 0.0)))
    if mv_vol >= target_vol - 1e-6:
        return x_mv

    starts = [x_mv]
    # Combinações lineares entre mínima variância e ativos de maior retorno
    top_idx = np.argsort(mu_ann)[::-1][: min(4, n)]
    for idx in top_idx:
        for alpha in (0.25, 0.55, 0.85):
            cand = (1.0 - alpha) * x_mv
            cand[idx] += alpha
            cand = np.minimum(cand, cap)
            if apply_priv_cap:
                p_sum = float(np.sum(cand[private_credit_idx]))
                if p_sum > private_credit_cap:
                    cand[private_credit_idx] *= private_credit_cap / p_sum
            s = float(np.sum(cand))
            if s > 0:
                starts.append(cand / s)

    best_w = x_mv
    best_ret = float(np.dot(x_mv, mu_ann))

    for x0 in starts:
        res = minimize(
            neg_return,
            x0,
            method="SLSQP",
            jac=neg_return_jac,
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 600},
        )
        if res.success and np.isfinite(res.x).all():
            w_cand = _clean_weights(res.x)
            vol_cand = float(np.sqrt(max(w_cand @ reg_cov @ w_cand, 0.0)))
            priv_cand = float(np.sum(w_cand[private_credit_idx])) if apply_priv_cap else 0.0
            if vol_cand <= target_vol + 2e-3 and (not apply_priv_cap or priv_cand <= private_credit_cap + 2e-3):
                r_cand = float(np.dot(w_cand, mu_ann))
                if r_cand > best_ret:
                    best_ret = r_cand
                    best_w = w_cand

    return _clean_weights(best_w)


def optimize_regime(
    real_returns_aligned: pd.DataFrame,
    macro_mensal: pd.DataFrame,
    ativos_meta: dict[str, dict[str, Any]],
    include_real_estate: bool,
    real_returns_full: pd.DataFrame | None = None,
    n_frontier_points: int = 25,
    ir_cdi_ref: float = 0.15,
    exclude_individual_stocks: bool = True,
) -> dict[str, Any]:
    """Executa otimização de Markowitz com grandes blocos (ETFs, Tesouro, RF, FII e Imóveis).

    Ações individuais (classe == 'ACOES') ficam disponíveis para consulta/busca na Área 1
    e no construtor manual, mas são excluídas da alocação automática para evitar risco
    idiossincrático e viés de retrospectiva (hindsight bias).
    """
    all_ids = list(real_returns_aligned.columns)
    eligible_ids = []
    for aid in all_ids:
        classe = ativos_meta[aid]["classe"]
        if not include_real_estate and classe == "IMOVEL":
            continue
        if exclude_individual_stocks and classe == "ACOES":
            continue
        eligible_ids.append(aid)

    # Fallback se o universo de teste tiver apenas ações (mantém compatibilidade com testes sintéticos)
    if len(eligible_ids) < 2:
        eligible_ids = [
            aid for aid in all_ids if include_real_estate or ativos_meta[aid]["classe"] != "IMOVEL"
        ]

    if len(eligible_ids) < 2:
        raise ValueError("São necessários ao menos 2 ativos elegíveis para otimização de portfólio.")

    aligned_sub = real_returns_aligned[eligible_ids]
    common = aligned_sub.index.intersection(macro_mensal.index)
    aligned_sub = aligned_sub.loc[common]

    # Painel completo (até 120 meses por ativo) para estimar mu e covariância sem truncar 10 anos
    est_panel = (
        real_returns_full[eligible_ids]
        if real_returns_full is not None
        else aligned_sub
    )

    cdi_m_full = macro_mensal["cdi"]
    ipca_m_full = macro_mensal["ipca"]
    rf_real_aa = compute_real_return_fisher(
        compute_net_annual_return(annualize_return(cdi_m_full), ir_cdi_ref),
        annualize_return(ipca_m_full),
    )

    cdi_m_common = macro_mensal.loc[common, "cdi"]
    ipca_m_common = macro_mensal.loc[common, "ipca"]
    cdi_real_common = compute_monthly_real_returns(
        compute_net_monthly_returns(cdi_m_common, ir_cdi_ref), ipca_m_common
    )

    mu_mensal = np.array(
        [float(est_panel[aid].dropna().mean()) for aid in eligible_ids],
        dtype=float,
    )
    mu_ann = (1.0 + mu_mensal) ** 12.0 - 1.0
    cov_mensal = _safe_pairwise_covariance(est_panel)
    cov_ann = cov_mensal * 12.0

    if not (np.isfinite(mu_ann).all() and np.isfinite(cov_ann).all()):
        raise ValueError("Vetor de retornos esperados ou matriz de covariância contém NaN/Inf.")

    # Índices de Crédito Privado (RENDA_FIXA_CDI) para aplicar o teto de 20%
    private_credit_idx = [
        i for i, aid in enumerate(eligible_ids) if ativos_meta[aid]["classe"] == "RENDA_FIXA_CDI"
    ]

    # Ótimo irrestrito teórico de Máximo Sharpe (para transparência pedagógica no dashboard)
    w_unconstrained_sharpe = _solve_max_sharpe(mu_ann, cov_ann, rf_real_aa, max_weight=1.0)
    otimo_irrestrito = _compute_portfolio_stats(
        w_unconstrained_sharpe,
        eligible_ids,
        all_ids,
        aligned_sub,
        mu_mensal,
        cov_mensal,
        cdi_real_common,
        rf_real_aa,
    )

    # Vetor de Betas em relação ao Ibovespa (BOVA11) para o critério Treynor
    if "BOVA11" in aligned_sub.columns:
        bova_s = aligned_sub["BOVA11"].astype(float)
        beta_vec = np.array(
            [compute_beta(aligned_sub[aid].astype(float), bova_s) for aid in eligible_ids],
            dtype=float,
        )
    else:
        beta_vec = np.ones(len(eligible_ids), dtype=float)

    # Otimização dos 3 perfis para TODOS os 5 índices (Omega, Sharpe, Sortino, Treynor, Modigliani M²)
    otimizacoes_por_indice: dict[str, Any] = {}
    for crit_key, crit_meta in OPTIMIZATION_CRITERIA_META.items():
        if crit_key == "modigliani" and "sharpe" in otimizacoes_por_indice:
            # M² = rf + Sharpe * vol_bench (transformação linear positiva exata do Sharpe)
            crit_carteiras = otimizacoes_por_indice["sharpe"]["carteiras"]
        else:
            crit_carteiras = {}
            for prof_key, prof in TARGET_VOL_PROFILES.items():
                w_opt = _solve_banded_criterion(
                    criterion=crit_key,
                    mu_ann=mu_ann,
                    cov_ann=cov_ann,
                    rf_real_aa=rf_real_aa,
                    real_returns_aligned_sub=aligned_sub,
                    cdi_real_m=cdi_real_common,
                    beta_vec=beta_vec,
                    min_vol=prof["min_vol"],
                    max_vol=prof["target_vol"],
                    private_credit_idx=private_credit_idx,
                    private_credit_cap=PRIVATE_CREDIT_CAP,
                    max_single_weight=prof["max_single"],
                )
                stats_p = _compute_portfolio_stats(
                    w_opt,
                    eligible_ids,
                    all_ids,
                    aligned_sub,
                    mu_mensal,
                    cov_mensal,
                    cdi_real_common,
                    rf_real_aa,
                )
                stats_p["vol_alvo_aa"] = float(prof["target_vol"])
                crit_carteiras[prof_key] = stats_p

        otimizacoes_por_indice[crit_key] = {
            "indice": crit_key,
            "titulo": crit_meta["titulo"],
            "quando_usar": crit_meta["quando_usar"],
            "carteiras": crit_carteiras,
        }

    def _build_criterion_frontier(crit_key: str, n_pts: int = 16) -> list[dict[str, Any]]:
        """Constrói a curva de fronteira eficiente no espaço natural de risco de cada índice."""
        R_mat = aligned_sub.to_numpy(dtype=float)
        cdi_arr = cdi_real_common.to_numpy(dtype=float)
        pts: list[dict[str, Any]] = []
        vol_cap_max = min(float(np.sqrt(max(np.max(np.diag(cov_ann)), 1e-6))), 0.22)
        grid = np.linspace(0.015, vol_cap_max, n_pts)
        prev_w: np.ndarray | None = None
        for tv in grid:
            if crit_key in ("sharpe", "modigliani"):
                w_p = _solve_target_volatility(
                    mu_ann=mu_ann,
                    cov_ann=cov_ann,
                    target_vol=float(tv),
                    private_credit_idx=private_credit_idx,
                    private_credit_cap=PRIVATE_CREDIT_CAP,
                    max_single_weight=0.65,
                )
            else:
                w_p = _solve_banded_criterion(
                    criterion=crit_key,
                    mu_ann=mu_ann,
                    cov_ann=cov_ann,
                    rf_real_aa=rf_real_aa,
                    real_returns_aligned_sub=aligned_sub,
                    cdi_real_m=cdi_real_common,
                    beta_vec=beta_vec,
                    min_vol=max(0.0, float(tv) - 0.015),
                    max_vol=float(tv),
                    private_credit_idx=private_credit_idx,
                    private_credit_cap=PRIVATE_CREDIT_CAP,
                    max_single_weight=0.65,
                    fast_mode=True,
                    warm_start=prev_w,
                )
            prev_w = w_p
            port_m_arr = R_mat @ w_p
            vol_p = float(np.sqrt(max(w_p @ cov_ann @ w_p, 0.0)))
            ret_p = float(np.dot(w_p, mu_ann))
            lpm1_p = compute_lpm1_aa(port_m_arr, cdi_arr)
            downside_p = compute_downside_deviation_aa(port_m_arr, cdi_arr)
            omega_p = compute_omega_ratio(port_m_arr, cdi_arr)
            sharpe_p = compute_sharpe_ratio(ret_p, rf_real_aa, vol_p)
            sortino_p = compute_sortino_ratio(ret_p, rf_real_aa, downside_p)
            beta_p = float(np.dot(w_p, beta_vec))
            pts.append(
                {
                    "retorno_real_aa": ret_p,
                    "volatilidade_aa": vol_p,
                    "lpm1_aa": lpm1_p,
                    "downside_deviation_aa": downside_p,
                    "beta_ibov": beta_p,
                    "omega_ratio": omega_p,
                    "sharpe_ratio": sharpe_p,
                    "sortino_ratio": sortino_p,
                }
            )
        # Garante que os 3 perfis do critério também façam parte do envelope superior da curva
        for p_stat in otimizacoes_por_indice[crit_key]["carteiras"].values():
            pts.append(
                {
                    "retorno_real_aa": float(p_stat["retorno_real_aa"]),
                    "volatilidade_aa": float(p_stat["volatilidade_aa"]),
                    "lpm1_aa": float(p_stat["lpm1_aa"]),
                    "downside_deviation_aa": float(p_stat["downside_deviation_aa"]),
                    "beta_ibov": float(p_stat["beta_ibov"]),
                    "omega_ratio": float(p_stat["omega_ratio"]),
                    "sharpe_ratio": float(p_stat["sharpe_ratio"]),
                    "sortino_ratio": float(p_stat["sortino_ratio"]),
                }
            )
        x_key = (
            "lpm1_aa"
            if crit_key == "omega"
            else "downside_deviation_aa"
            if crit_key == "sortino"
            else "beta_ibov"
            if crit_key == "treynor"
            else "volatilidade_aa"
        )
        pts.sort(key=lambda pt: pt[x_key])
        # Mantém envelope não-dominado (retorno crescente com o risco) para curva limpa e monotônica
        envelope: list[dict[str, Any]] = []
        best_r = -1e9
        for pt in pts:
            if pt["retorno_real_aa"] >= best_r - 1e-4:
                envelope.append(pt)
                best_r = max(best_r, pt["retorno_real_aa"])
        return envelope if len(envelope) >= 2 else pts

    for crit_key in OPTIMIZATION_CRITERIA_META:
        if crit_key == "modigliani" and "sharpe" in otimizacoes_por_indice:
            otimizacoes_por_indice[crit_key]["fronteira_curva"] = otimizacoes_por_indice["sharpe"][
                "fronteira_curva"
            ]
        else:
            otimizacoes_por_indice[crit_key]["fronteira_curva"] = _build_criterion_frontier(
                crit_key, n_pts=min(n_frontier_points, 10)
            )

    # Carteiras padrão do regime: Índice Omega (Ω)
    carteiras = otimizacoes_por_indice["omega"]["carteiras"]

    # Fronteira Eficiente PRÁTICA (com teto de 20% em Crédito Privado -> onde ficam as 3 estrelas!)
    frontier_pratica: list[dict[str, Any]] = []
    vol_max_pratica = float(np.sqrt(max(np.max(np.diag(cov_ann)), 1e-6)))
    vol_grid = np.linspace(0.012, min(vol_max_pratica, 0.22), n_frontier_points)
    for tv in vol_grid:
        w_p = _solve_target_volatility(
            mu_ann=mu_ann,
            cov_ann=cov_ann,
            target_vol=float(tv),
            private_credit_idx=private_credit_idx,
            private_credit_cap=PRIVATE_CREDIT_CAP,
            max_single_weight=0.65,
        )
        vol_p = float(np.sqrt(max(w_p @ cov_ann @ w_p, 0.0)))
        ret_p = float(np.dot(w_p, mu_ann))
        sharpe_p = compute_sharpe_ratio(ret_p, rf_real_aa, vol_p)
        weights_dict = {aid: 0.0 for aid in all_ids}
        for i, aid in enumerate(eligible_ids):
            weights_dict[aid] = float(w_p[i])
        frontier_pratica.append(
            {
                "retorno_real_aa": ret_p,
                "volatilidade_aa": vol_p,
                "sharpe_ratio": sharpe_p,
                "pesos": weights_dict,
            }
        )
    # Ordena por volatilidade crescente para traçado limpo
    frontier_pratica.sort(key=lambda pt: pt["volatilidade_aa"])

    # Fronteira Eficiente Teórica Irrestrita (referência tracejada 0 <= w <= 1)
    w_unconstrained_min = _solve_min_variance(cov_ann, max_weight=1.0)
    r_front_min = float(np.dot(w_unconstrained_min, mu_ann))
    r_front_max = float(np.max(mu_ann))
    frontier_teorica: list[dict[str, Any]] = []
    if r_front_max - r_front_min > 1e-6:
        targets = np.linspace(r_front_min, r_front_max, n_frontier_points)
    else:
        targets = np.array([r_front_min])

    for target in targets:
        w_pt = _solve_min_variance(cov_ann, target_return=float(target), mu_ann=mu_ann, max_weight=1.0)
        vol_pt = float(np.sqrt(max(w_pt @ cov_ann @ w_pt, 0.0)))
        ret_pt = float(np.dot(w_pt, mu_ann))
        sharpe_pt = compute_sharpe_ratio(ret_pt, rf_real_aa, vol_pt)
        weights_dict = {aid: 0.0 for aid in all_ids}
        for i, aid in enumerate(eligible_ids):
            weights_dict[aid] = float(w_pt[i])
        frontier_teorica.append(
            {
                "retorno_real_aa": ret_pt,
                "volatilidade_aa": vol_pt,
                "sharpe_ratio": sharpe_pt,
                "pesos": weights_dict,
            }
        )

    # Validação obrigatória de pesos em TODOS os 5 critérios (Seção 6 do GEMINI.md)
    for crit_key, crit_obj in otimizacoes_por_indice.items():
        for nome_cart, cart in crit_obj["carteiras"].items():
            pesos = cart["pesos"]
            soma = sum(pesos.values())
            if abs(soma - 1.0) >= 1e-6:
                raise ValueError(f"Soma de pesos inválida em '{crit_key}/{nome_cart}': {soma}")
            if any(v < 0.0 for v in pesos.values()):
                raise ValueError(f"Peso negativo detectado em '{crit_key}/{nome_cart}'.")
            if not include_real_estate:
                for aid, w_val in pesos.items():
                    if ativos_meta[aid]["classe"] == "IMOVEL" and w_val != 0.0:
                        raise ValueError(
                            f"Ativo IMOVEL '{aid}' recebeu peso {w_val} no cenário Sem Imóveis."
                        )

    corr_df = _safe_correlation_matrix(est_panel)

    return {
        "regime": "com_imoveis" if include_real_estate else "sem_imoveis",
        "ativos_elegiveis": eligible_ids,
        "rf_real_aa": float(rf_real_aa),
        "teto_credito_privado": float(PRIVATE_CREDIT_CAP),
        "otimo_irrestrito_sharpe": otimo_irrestrito,
        "mu_mensal_map": {aid: float(mu_mensal[i]) for i, aid in enumerate(eligible_ids)},
        "cov_mensal_matrix": cov_mensal,
        "carteiras": carteiras,
        "otimizacoes_por_indice": otimizacoes_por_indice,
        "fronteira_eficiente": frontier_pratica,
        "fronteira_teorica": frontier_teorica,
        "matriz_correlacao": {
            "ativos": list(corr_df.columns),
            "valores": corr_df.to_numpy(dtype=float).tolist(),
        },
    }


def optimize_both_regimes(
    retornos_alinhados: pd.DataFrame,
    macro_mensal: pd.DataFrame,
    ativos_meta: dict[str, dict[str, Any]],
    retornos_individuais: dict[str, pd.Series] | None = None,
    n_frontier_points: int = 25,
    ir_cdi_ref: float = 0.15,
) -> dict[str, Any]:
    """Executa otimização completa nos dois regimes: Com Imóveis e Sem Imóveis."""
    real_matrix = build_net_real_returns_matrix(retornos_alinhados, macro_mensal, ativos_meta)
    real_full = (
        build_full_real_returns_panel(
            retornos_individuais=retornos_individuais,
            macro_mensal=macro_mensal,
            ativos_meta=ativos_meta,
            asset_order=list(retornos_alinhados.columns),
        )
        if retornos_individuais is not None
        else real_matrix
    )
    return {
        "real_returns_matrix": real_matrix,
        "real_returns_full": real_full,
        "com_imoveis": optimize_regime(
            real_returns_aligned=real_matrix,
            macro_mensal=macro_mensal,
            ativos_meta=ativos_meta,
            include_real_estate=True,
            real_returns_full=real_full,
            n_frontier_points=n_frontier_points,
            ir_cdi_ref=ir_cdi_ref,
        ),
        "sem_imoveis": optimize_regime(
            real_returns_aligned=real_matrix,
            macro_mensal=macro_mensal,
            ativos_meta=ativos_meta,
            include_real_estate=False,
            real_returns_full=real_full,
            n_frontier_points=n_frontier_points,
            ir_cdi_ref=ir_cdi_ref,
        ),
    }
