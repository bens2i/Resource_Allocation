"""Simulação de Monte Carlo multivariada via Decomposição de Cholesky."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _safe_cholesky(cov_matrix: np.ndarray) -> np.ndarray:
    """Decomposição de Cholesky robusta para matrizes semidefinidas positivas."""
    cov = np.asarray(cov_matrix, dtype=float)
    cov = 0.5 * (cov + cov.T)
    n = cov.shape[0]
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        # Ajuste mínimo de autovalores para garantir semidefinida positiva exata
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals_clipped = np.maximum(eigvals, 1e-12)
        cov_psd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T
        cov_psd = 0.5 * (cov_psd + cov_psd.T) + np.eye(n) * 1e-12
        return np.linalg.cholesky(cov_psd)


def simulate_portfolio_monte_carlo(
    real_returns_df: pd.DataFrame,
    weights: dict[str, float],
    n_simulacoes: int = 2000,
    horizonte_anos: int = 20,
    seed: int = 42,
    patrimonio_inicial: float = 100.0,
    mu_mensal_override: np.ndarray | None = None,
    cov_mensal_override: np.ndarray | None = None,
    asset_ids_override: list[str] | None = None,
) -> dict[str, Any]:
    """Projeta a acumulação real de um portfólio via Monte Carlo multivariado (Cholesky).

    Retorna percentis (P10, P25, P50, P75, P90) em base real e a probabilidade
    de retorno real acumulado negativo por ano (evidenciando risco de curto prazo).
    """
    asset_ids = list(asset_ids_override) if asset_ids_override is not None else list(real_returns_df.columns)
    w = np.array([float(weights.get(aid, 0.0)) for aid in asset_ids], dtype=float)
    if abs(float(np.sum(w)) - 1.0) >= 1e-6:
        raise ValueError(f"Soma dos pesos no Monte Carlo difere de 1.0: {np.sum(w)}")

    if mu_mensal_override is not None and cov_mensal_override is not None:
        mu_m = np.asarray(mu_mensal_override, dtype=float)
        cov_m = np.asarray(cov_mensal_override, dtype=float)
    else:
        mu_m = real_returns_df[asset_ids].mean(axis=0).to_numpy(dtype=float)
        cov_m = real_returns_df[asset_ids].cov(ddof=1).to_numpy(dtype=float)
    if not (np.isfinite(mu_m).all() and np.isfinite(cov_m).all()):
        raise ValueError("Parâmetros do Monte Carlo contêm NaN ou Inf.")

    chol = _safe_cholesky(cov_m)
    n_assets = len(asset_ids)
    n_months = int(horizonte_anos) * 12

    rng = np.random.default_rng(int(seed))
    # Z shape: (n_simulacoes, n_months, n_assets)
    z = rng.standard_normal((int(n_simulacoes), n_months, n_assets))
    # Retornos correlacionados dos ativos -> projeção direta no portfólio:
    # r_port = mu_p + z @ (chol.T @ w)
    mu_p = float(np.dot(mu_m, w))
    chol_w = chol.T @ w  # shape (n_assets,)
    port_monthly_returns = mu_p + np.tensordot(z, chol_w, axes=([2], [0]))
    # Limita perda mensal extrema em -95% para evitar riqueza negativa impossível
    port_monthly_returns = np.clip(port_monthly_returns, -0.95, None)

    growth_factors = np.cumprod(1.0 + port_monthly_returns, axis=1)
    wealth_paths = patrimonio_inicial * growth_factors  # shape (n_sim, n_months)

    anos = list(range(0, horizonte_anos + 1))
    p10 = [float(patrimonio_inicial)]
    p25 = [float(patrimonio_inicial)]
    p50 = [float(patrimonio_inicial)]
    p75 = [float(patrimonio_inicial)]
    p90 = [float(patrimonio_inicial)]
    prob_negativo_por_ano: list[dict[str, Any]] = []

    for ano in range(1, horizonte_anos + 1):
        month_idx = ano * 12 - 1
        snap = wealth_paths[:, month_idx]
        q10, q25, q50, q75, q90 = np.percentile(snap, [10, 25, 50, 75, 90])
        p10.append(float(q10))
        p25.append(float(q25))
        p50.append(float(q50))
        p75.append(float(q75))
        p90.append(float(q90))

        prob_neg = float(np.mean(snap < patrimonio_inicial))
        prob_negativo_por_ano.append(
            {
                "ano": ano,
                "prob_retorno_real_negativo": prob_neg,
                "mediana_real": float(q50),
                "p10_real": float(q10),
                "p90_real": float(q90),
            }
        )

    result = {
        "patrimonio_base": float(patrimonio_inicial),
        "n_simulacoes": int(n_simulacoes),
        "horizonte_anos": int(horizonte_anos),
        "anos": anos,
        "percentis": {
            "p10": p10,
            "p25": p25,
            "p50": p50,
            "p75": p75,
            "p90": p90,
        },
        "prob_negativo_por_ano": prob_negativo_por_ano,
    }
    return result


def run_monte_carlo_all_regimes(
    real_returns_matrix: pd.DataFrame,
    opt_results: dict[str, Any],
    n_simulacoes: int = 2000,
    horizonte_anos: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Executa simulações de Monte Carlo para todas as carteiras e critérios nos dois regimes."""
    output: dict[str, Any] = {}
    for regime in ("com_imoveis", "sem_imoveis"):
        reg_data = opt_results[regime]
        elig_ids = reg_data.get("ativos_elegiveis", list(real_returns_matrix.columns))
        mu_map = reg_data.get("mu_mensal_map")
        cov_mat = reg_data.get("cov_mensal_matrix")
        mu_vec = (
            np.array([mu_map[aid] for aid in elig_ids], dtype=float)
            if mu_map is not None
            else None
        )

        def _run_bundle(carteiras_dict: dict[str, Any]) -> dict[str, Any]:
            res_bundle: dict[str, Any] = {}
            for idx, (nome_cart, cart_data) in enumerate(carteiras_dict.items()):
                res_bundle[nome_cart] = simulate_portfolio_monte_carlo(
                    real_returns_df=real_returns_matrix,
                    weights=cart_data["pesos"],
                    n_simulacoes=n_simulacoes,
                    horizonte_anos=horizonte_anos,
                    seed=seed + idx,
                    patrimonio_inicial=100.0,
                    mu_mensal_override=mu_vec,
                    cov_mensal_override=cov_mat,
                    asset_ids_override=elig_ids if (mu_vec is not None and cov_mat is not None) else None,
                )
            return res_bundle

        by_index: dict[str, Any] = {}
        opt_by_idx = reg_data.get("otimizacoes_por_indice", {})
        for crit_key, crit_bundle in opt_by_idx.items():
            if crit_key == "modigliani" and "sharpe" in by_index:
                by_index[crit_key] = by_index["sharpe"]
            else:
                by_index[crit_key] = _run_bundle(crit_bundle["carteiras"])

        default_mc = by_index.get("omega") or _run_bundle(reg_data["carteiras"])
        output[regime] = {
            **default_mc,
            "_por_indice": by_index,
        }
    return output
