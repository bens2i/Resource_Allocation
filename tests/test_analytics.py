"""Testes unitários para returns.py, risk.py, optimizer.py e monte_carlo.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics.monte_carlo import run_monte_carlo_all_regimes, simulate_portfolio_monte_carlo
from src.analytics.optimizer import optimize_both_regimes
from src.analytics.returns import (
    annualize_return,
    compute_macro_summary,
    compute_net_annual_return,
    compute_net_monthly_returns,
    compute_real_return_fisher,
    convert_usd_to_brl,
)
from src.analytics.risk import (
    RESUMO_METRICAS_COLUMNS,
    compute_all_assets_metrics,
    compute_beta,
    compute_downside_deviation_aa,
    compute_drawdown_stats,
    compute_inflation_risk_pct,
    compute_modigliani_m2,
    compute_omega_ratio,
    compute_sharpe_ratio,
    compute_sortino_ratio,
    compute_treynor_ratio,
    compute_var_cvar_95,
    compute_volatility_aa,
)


def _make_synthetic_market():
    idx = pd.date_range("2016-01-31", periods=120, freq="ME")
    rng = np.random.default_rng(123)

    cdi = pd.Series(np.full(120, 0.008), index=idx, name="cdi")
    selic = pd.Series(np.full(120, 0.0082), index=idx, name="selic")
    ipca = pd.Series(np.full(120, 0.004), index=idx, name="ipca")
    igpm = pd.Series(np.full(120, 0.0045), index=idx, name="igpm")
    ptax_nivel = pd.Series(np.linspace(3.5, 5.5, 120), index=idx, name="ptax_nivel")
    ptax_var = ptax_nivel.pct_change().fillna(0.004).rename("ptax_var")
    macro = pd.DataFrame(
        {
            "cdi": cdi,
            "selic": selic,
            "ipca": ipca,
            "igpm": igpm,
            "ptax_nivel": ptax_nivel,
            "ptax_var": ptax_var,
        },
        index=idx,
    )

    retornos_ind = {
        "CDB_100": pd.Series(np.full(120, 0.008), index=idx),
        "TESOURO_IPCA": pd.Series(0.009 + rng.normal(0.0, 0.025, 120), index=idx),
        "BOVA11": pd.Series(0.011 + rng.normal(0.0, 0.055, 120), index=idx),
        "IVVB11": pd.Series(0.014 + rng.normal(0.0, 0.045, 120), index=idx),
        "IMOVEL_RES": pd.Series(0.0095 + rng.normal(0.0, 0.022, 120), index=idx),
    }
    ativos_meta = {
        "CDB_100": {
            "id_ativo": "CDB_100",
            "nome": "CDB 100% CDI",
            "classe": "RENDA_FIXA_CDI",
            "liquidez_dias": 1,
            "aliquota_ir": 0.15,
        },
        "TESOURO_IPCA": {
            "id_ativo": "TESOURO_IPCA",
            "nome": "Tesouro IPCA+",
            "classe": "TESOURO_DIRETO",
            "liquidez_dias": 1,
            "aliquota_ir": 0.15,
        },
        "BOVA11": {
            "id_ativo": "BOVA11",
            "nome": "ETF Ibovespa",
            "classe": "ETF_BRASIL",
            "liquidez_dias": 2,
            "aliquota_ir": 0.15,
        },
        "IVVB11": {
            "id_ativo": "IVVB11",
            "nome": "ETF S&P 500",
            "classe": "ETF_INTERNACIONAL",
            "liquidez_dias": 2,
            "aliquota_ir": 0.15,
        },
        "IMOVEL_RES": {
            "id_ativo": "IMOVEL_RES",
            "nome": "Imóvel Residencial",
            "classe": "IMOVEL",
            "liquidez_dias": 180,
            "aliquota_ir": 0.15,
        },
    }
    retornos_alinhados = pd.DataFrame(retornos_ind, index=idx)
    return macro, retornos_ind, retornos_alinhados, ativos_meta


def test_returns_formulas_exact():
    idx = pd.date_range("2024-01-31", periods=3, freq="ME")
    r_usd = pd.Series([0.02, -0.01, 0.03], index=idx)
    var_ptax = pd.Series([0.01, 0.02, -0.01], index=idx)
    r_brl = convert_usd_to_brl(r_usd, var_ptax)
    expected = (1.0 + r_usd) * (1.0 + var_ptax) - 1.0
    assert np.allclose(r_brl.values, expected.values)

    # Fisher equation: ((1 + 0.10) / (1 + 0.05)) - 1
    real = compute_real_return_fisher(0.10, 0.05)
    assert abs(real - ((1.10 / 1.05) - 1.0)) < 1e-12

    # Net monthly return annualization identity
    s = pd.Series([0.01, -0.005, 0.02, 0.015] * 6)
    r_nom_aa = annualize_return(s)
    r_liq_aa = compute_net_annual_return(r_nom_aa, 0.15)
    s_liq = compute_net_monthly_returns(s, 0.15)
    assert abs(annualize_return(s_liq) - r_liq_aa) < 1e-10


def test_risk_formulas_and_edge_cases():
    # Zero vol and zero downside -> Sharpe and Sortino must be 0.0
    assert compute_sharpe_ratio(0.10, 0.08, 0.0) == 0.0
    assert compute_sortino_ratio(0.10, 0.08, 0.0) == 0.0

    # Drawdown & recovery time: +10%, -20%, +5%, +5%, +20% (recovers on 5th month -> 3 months below peak)
    r = np.array([0.10, -0.20, 0.05, 0.05, 0.25])
    max_dd, tempo_rec = compute_drawdown_stats(r)
    assert abs(max_dd - (-0.20)) < 1e-12
    assert tempo_rec == 3

    # VaR & CVaR
    samples = np.linspace(-0.10, 0.10, 100)
    var95, cvar95 = compute_var_cvar_95(samples)
    assert cvar95 <= var95 < 0.0

    # Downside deviation & inflation risk
    cdi = np.full(10, 0.01)
    r_test = np.array([0.02, 0.00, 0.01, -0.02, 0.03, 0.005, 0.01, -0.01, 0.02, 0.01])
    dd = compute_downside_deviation_aa(r_test, cdi)
    expected_dd = np.sqrt(np.mean(np.minimum(r_test - cdi, 0.0) ** 2)) * np.sqrt(12.0)
    assert abs(dd - expected_dd) < 1e-12

    ipca = np.full(10, 0.006)
    assert abs(compute_inflation_risk_pct(r_test, ipca) - 0.4) < 1e-12

    # Volatilidade anualizada
    assert abs(compute_volatility_aa(r_test) - np.std(r_test, ddof=1) * np.sqrt(12.0)) < 1e-12

    # Omega, Beta, Treynor e Modigliani M²
    # r = [0.03, 0.02, 0.00], thr = 0.01 -> gains = 0.02 + 0.01 = 0.03, losses = 0.01 -> Omega = 3.0
    assert compute_omega_ratio(np.array([0.03, 0.02, 0.00]), np.array([0.01, 0.01, 0.01])) == pytest.approx(3.0)
    # Sem perdas abaixo do threshold -> capped em max_cap (nunca Inf)
    assert compute_omega_ratio(np.array([0.02, 0.03]), np.array([0.01, 0.01]), max_cap=10.0) == 10.0
    # Beta consigo mesmo = 1.0
    bench = np.array([0.02, -0.03, 0.04, -0.01, 0.05])
    assert compute_beta(bench, bench) == pytest.approx(1.0)
    assert compute_treynor_ratio(0.15, 0.10, 1.0) == pytest.approx(0.05)
    assert compute_treynor_ratio(0.15, 0.10, 0.01) == 0.0  # |beta| < 0.05 -> 0.0
    assert compute_modigliani_m2(0.5, 0.08, 0.20) == pytest.approx(0.18)


def test_all_assets_metrics_schema_and_score():
    macro, retornos_ind, _, ativos_meta = _make_synthetic_market()
    summary_macro = compute_macro_summary(macro)
    assert summary_macro["meses_macro"] == 120
    assert summary_macro["ptax_atual"] == pytest.approx(5.5)

    df = compute_all_assets_metrics(retornos_ind, macro, ativos_meta)
    assert list(df.columns) == list(RESUMO_METRICAS_COLUMNS)
    assert len(df) == len(retornos_ind)
    assert (df["score_risco_0_100"] >= 0.0).all()
    assert (df["score_risco_0_100"] <= 100.0).all()
    # CDB com vol 0 e liquidez 1 dia deve ter score muito menor que BOVA11
    score_cdb = float(df.loc[df["id_ativo"] == "CDB_100", "score_risco_0_100"].iloc[0])
    score_bova = float(df.loc[df["id_ativo"] == "BOVA11", "score_risco_0_100"].iloc[0])
    assert score_cdb < score_bova


def test_optimizer_both_regimes_constraints():
    macro, _, retornos_alinhados, ativos_meta = _make_synthetic_market()
    opt = optimize_both_regimes(retornos_alinhados, macro, ativos_meta, n_frontier_points=15)

    for regime in ("com_imoveis", "sem_imoveis"):
        reg_data = opt[regime]
        assert len(reg_data["fronteira_eficiente"]) >= 5
        corr = np.array(reg_data["matriz_correlacao"]["valores"])
        assert np.isfinite(corr).all()
        assert np.allclose(np.diag(corr), 1.0)
        assert np.allclose(corr, corr.T, atol=1e-10)

        for nome_cart, cart in reg_data["carteiras"].items():
            pesos = cart["pesos"]
            assert abs(sum(pesos.values()) - 1.0) < 1e-6, f"Soma pesos {regime}/{nome_cart}"
            assert all(w >= 0.0 for w in pesos.values())
            if regime == "sem_imoveis":
                assert pesos["IMOVEL_RES"] == 0.0
            if cart["volatilidade_aa"] > 1e-6:
                pcr_sum = sum(cart["contribuicao_percentual_risco"].values())
                assert abs(pcr_sum - 1.0) < 1e-5

        # Mínima variância tem volatilidade <= equilibrada <= arrojada (com tolerância numérica)
        v_cons = reg_data["carteiras"]["conservadora"]["volatilidade_aa"]
        v_eq = reg_data["carteiras"]["equilibrada"]["volatilidade_aa"]
        v_arr = reg_data["carteiras"]["arrojada"]["volatilidade_aa"]
        assert v_cons <= v_eq + 1e-4
        assert v_cons <= v_arr + 1e-4


def test_monte_carlo_cholesky_and_short_term_negative_risk():
    macro, _, retornos_alinhados, ativos_meta = _make_synthetic_market()
    opt = optimize_both_regimes(retornos_alinhados, macro, ativos_meta, n_frontier_points=10)
    real_mat = opt["real_returns_matrix"]

    mc_all = run_monte_carlo_all_regimes(
        real_returns_matrix=real_mat,
        opt_results=opt,
        n_simulacoes=1000,
        horizonte_anos=15,
        seed=42,
    )

    # Verifica determinismo
    mc_repeat = simulate_portfolio_monte_carlo(
        real_returns_df=real_mat,
        weights=opt["com_imoveis"]["carteiras"]["arrojada"]["pesos"],
        n_simulacoes=1000,
        horizonte_anos=15,
        seed=44,
    )
    assert np.allclose(
        mc_all["com_imoveis"]["arrojada"]["percentis"]["p50"],
        mc_repeat["percentis"]["p50"],
    )

    # Verifica ordenação dos percentis P10 <= P25 <= P50 <= P75 <= P90
    arr_mc = mc_all["com_imoveis"]["arrojada"]
    p = arr_mc["percentis"]
    for i in range(len(arr_mc["anos"])):
        assert p["p10"][i] <= p["p25"][i] <= p["p50"][i] <= p["p75"][i] <= p["p90"][i]

    # Carteira arrojada deve exibir risco real negativo relevante no ano 1 e menor no ano 15
    prob_ano_1 = arr_mc["prob_negativo_por_ano"][0]["prob_retorno_real_negativo"]
    prob_ano_15 = arr_mc["prob_negativo_por_ano"][-1]["prob_retorno_real_negativo"]
    assert prob_ano_1 > 0.05
    assert prob_ano_15 < prob_ano_1


def test_macro_summary_uses_latest_daily_bcb_selic_and_ptax():
    macro, _, _, _ = _make_synthetic_market()
    # Macro termina em 2025-12-31 com PTAX 5.5, mas série diária BCB tem pregão mais recente em 2026-01-15
    daily_idx = pd.bdate_range("2025-01-02", "2026-01-15")
    selic_daily = pd.DataFrame({"valor": np.full(len(daily_idx), 0.050788)}, index=daily_idx)
    cdi_daily = pd.DataFrame({"valor": np.full(len(daily_idx), 0.050788)}, index=daily_idx)
    ptax_daily = pd.DataFrame({"valor": np.linspace(5.20, 5.75, len(daily_idx))}, index=daily_idx)

    summary = compute_macro_summary(
        macro,
        bcb_data={"selic": selic_daily, "cdi": cdi_daily, "ptax": ptax_daily},
    )
    assert summary["ptax_atual"] == pytest.approx(5.75)
    assert summary["ptax_data_ref"] == "2026-01-15"
    expected_selic_aa = (1.0 + 0.050788 / 100.0) ** 252 - 1.0
    assert summary["selic_atual_aa"] == pytest.approx(expected_selic_aa, rel=1e-6)
    assert summary["selic_data_ref"] == "2026-01-15"
