"""Cálculos de retorno nominal, líquido de IR, real (Fisher) e conversão cambial."""

from __future__ import annotations

import numpy as np
import pandas as pd


def convert_usd_to_brl(
    r_mensal_usd: pd.Series,
    var_mensal_ptax: pd.Series,
) -> pd.Series:
    """Converte retornos mensais em USD para BRL: (1 + r_usd) * (1 + var_ptax) - 1."""
    common = r_mensal_usd.index.intersection(var_mensal_ptax.index)
    if len(common) == 0:
        raise ValueError("Sem datas em comum entre série em USD e variação do PTAX.")
    res = (1.0 + r_mensal_usd.loc[common].astype(float)) * (
        1.0 + var_mensal_ptax.loc[common].astype(float)
    ) - 1.0
    res.name = r_mensal_usd.name
    return res


def annualize_return(r_mensal: pd.Series | np.ndarray) -> float:
    """Calcula a taxa anualizada composta (CAGR) a partir de retornos mensais."""
    arr = np.asarray(r_mensal, dtype=float)
    if arr.size == 0:
        raise ValueError("Série de retornos vazia para anualização.")
    if not np.isfinite(arr).all():
        raise ValueError("Série de retornos contém NaN ou Inf.")
    growth = float(np.prod(1.0 + arr))
    if growth <= 0.0:
        return -1.0
    return float(growth ** (12.0 / arr.size) - 1.0)


def compute_net_annual_return(retorno_nominal_aa: float, aliquota_ir: float) -> float:
    """Aplica alíquota efetiva de IR sobre ganhos positivos anualizados."""
    if not (0.0 <= aliquota_ir <= 1.0):
        raise ValueError(f"aliquota_ir inválida: {aliquota_ir}")
    if retorno_nominal_aa <= 0.0 or aliquota_ir == 0.0:
        return float(retorno_nominal_aa)
    return float(retorno_nominal_aa * (1.0 - aliquota_ir))


def compute_net_monthly_returns(
    r_mensal_nominal: pd.Series,
    aliquota_ir: float,
) -> pd.Series:
    """Deriva série mensal líquida consistente com o retorno anual líquido efetivo.

    Preserva exatamente a identidade de anualização:
    annualize_return(r_mensal_liquido) == compute_net_annual_return(r_nom_aa, aliquota_ir),
    sem penalizar volatilidade com imposto fantasma sobre oscilações mensais.
    """
    if not (0.0 <= aliquota_ir <= 1.0):
        raise ValueError(f"aliquota_ir inválida: {aliquota_ir}")
    s = r_mensal_nominal.astype(float).copy()
    if aliquota_ir == 0.0 or s.empty:
        return s

    r_nom_aa = annualize_return(s)
    r_liq_aa = compute_net_annual_return(r_nom_aa, aliquota_ir)
    if r_nom_aa <= 0.0 or abs(r_nom_aa - r_liq_aa) < 1e-15:
        return s

    drag_factor = ((1.0 + r_nom_aa) / (1.0 + r_liq_aa)) ** (1.0 / 12.0)
    net = (1.0 + s) / drag_factor - 1.0
    net.name = s.name
    return net


def compute_real_return_fisher(retorno_liquido_aa: float, ipca_aa: float) -> float:
    """Equação de Fisher: ((1 + retorno_liquido_aa) / (1 + ipca_aa)) - 1."""
    if 1.0 + ipca_aa <= 0.0:
        raise ValueError(f"IPCA anualizado inválido para Fisher: {ipca_aa}")
    return float(((1.0 + retorno_liquido_aa) / (1.0 + ipca_aa)) - 1.0)


def compute_monthly_real_returns(
    r_mensal_liquido: pd.Series,
    ipca_mensal: pd.Series,
) -> pd.Series:
    """Retorno mensal real via Fisher: (1 + r_liq_m) / (1 + ipca_m) - 1."""
    common = r_mensal_liquido.index.intersection(ipca_mensal.index)
    if len(common) == 0:
        raise ValueError("Sem datas em comum entre retornos líquidos e IPCA mensal.")
    res = (1.0 + r_mensal_liquido.loc[common].astype(float)) / (
        1.0 + ipca_mensal.loc[common].astype(float)
    ) - 1.0
    res.name = r_mensal_liquido.name
    return res


def compute_macro_summary(
    macro_mensal: pd.DataFrame,
    ir_cdi_ref: float = 0.15,
    bcb_data: dict[str, pd.DataFrame] | None = None,
) -> dict[str, float | int | str]:
    """Calcula indicadores macro vigentes (último pregão BCB), 12m e anualizados de 10 anos."""
    if macro_mensal.empty:
        raise ValueError("macro_mensal vazio.")

    tail12 = macro_mensal.iloc[-12:] if len(macro_mensal) >= 12 else macro_mensal
    ipca_12m = float(np.prod(1.0 + tail12["ipca"].to_numpy(dtype=float)) - 1.0)
    igpm_12m = float(np.prod(1.0 + tail12["igpm"].to_numpy(dtype=float)) - 1.0)
    selic_12m = float(np.prod(1.0 + tail12["selic"].to_numpy(dtype=float)) - 1.0)
    cdi_12m = float(np.prod(1.0 + tail12["cdi"].to_numpy(dtype=float)) - 1.0)

    # Taxas vigentes e Dólar PTAX a partir do último registro diário do BCB (evita defasagem do IPCA)
    selic_atual_aa = selic_12m
    selic_data_ref = str(macro_mensal.index[-1].date())
    cdi_atual_aa = cdi_12m
    cdi_data_ref = str(macro_mensal.index[-1].date())
    ptax_atual = float(macro_mensal["ptax_nivel"].iloc[-1])
    ptax_data_ref = str(macro_mensal.index[-1].date())

    if len(macro_mensal) >= 13:
        ptax_var_12m = float(
            macro_mensal["ptax_nivel"].iloc[-1] / macro_mensal["ptax_nivel"].iloc[-13] - 1.0
        )
    else:
        ptax_var_12m = float(np.prod(1.0 + tail12["ptax_var"].to_numpy(dtype=float)) - 1.0)

    if bcb_data:
        if "selic" in bcb_data and not bcb_data["selic"].empty:
            s_daily = bcb_data["selic"]["valor"].astype(float).sort_index()
            last_selic_d = float(s_daily.iloc[-1]) / 100.0
            selic_atual_aa = float((1.0 + last_selic_d) ** 252 - 1.0)
            selic_data_ref = str(s_daily.index[-1].date())
        if "cdi" in bcb_data and not bcb_data["cdi"].empty:
            c_daily = bcb_data["cdi"]["valor"].astype(float).sort_index()
            last_cdi_d = float(c_daily.iloc[-1]) / 100.0
            cdi_atual_aa = float((1.0 + last_cdi_d) ** 252 - 1.0)
            cdi_data_ref = str(c_daily.index[-1].date())
        if "ptax" in bcb_data and not bcb_data["ptax"].empty:
            p_daily = bcb_data["ptax"]["valor"].astype(float).sort_index()
            ptax_atual = float(p_daily.iloc[-1])
            ptax_data_ref = str(p_daily.index[-1].date())
            one_year_ago = p_daily.index[-1] - pd.DateOffset(years=1)
            prev_slice = p_daily[p_daily.index <= one_year_ago]
            if not prev_slice.empty and float(prev_slice.iloc[-1]) > 0:
                ptax_var_12m = float(ptax_atual / float(prev_slice.iloc[-1]) - 1.0)

    juros_reais_12m = compute_real_return_fisher(selic_atual_aa, ipca_12m)

    ipca_aa = annualize_return(macro_mensal["ipca"])
    igpm_aa = annualize_return(macro_mensal["igpm"])
    selic_aa = annualize_return(macro_mensal["selic"])
    cdi_aa = annualize_return(macro_mensal["cdi"])
    cdi_liquido_aa = compute_net_annual_return(cdi_aa, ir_cdi_ref)
    cdi_real_liquido_aa = compute_real_return_fisher(cdi_liquido_aa, ipca_aa)

    return {
        "ipca_12m": ipca_12m,
        "igpm_12m": igpm_12m,
        "selic_atual_aa": selic_atual_aa,
        "selic_data_ref": selic_data_ref,
        "selic_12m": selic_12m,
        "cdi_atual_aa": cdi_atual_aa,
        "cdi_data_ref": cdi_data_ref,
        "cdi_12m": cdi_12m,
        "ptax_atual": ptax_atual,
        "ptax_data_ref": ptax_data_ref,
        "ptax_var_12m": ptax_var_12m,
        "juros_reais_12m": juros_reais_12m,
        "ipca_aa": ipca_aa,
        "igpm_aa": igpm_aa,
        "selic_aa": selic_aa,
        "cdi_aa": cdi_aa,
        "cdi_liquido_aa": cdi_liquido_aa,
        "cdi_real_liquido_aa": cdi_real_liquido_aa,
        "data_inicio": str(macro_mensal.index[0].date()),
        "data_fim": str(macro_mensal.index[-1].date()),
        "meses_macro": int(len(macro_mensal)),
    }
