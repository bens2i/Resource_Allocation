"""Sincronizador de séries diárias e mensais em uma grade mensal única (10 anos)."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from src.collectors.manual_loader import generate_manual_monthly_returns


def _to_month_end_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx.to_period("M").to_timestamp(how="end").normalize()


def _compound_daily_rate_to_monthly(df: pd.DataFrame) -> pd.Series:
    """Converte série diária em % (CDI/Selic BCB) para retorno mensal composto em decimal."""
    s = df["valor"].astype(float).sort_index() / 100.0
    monthly = (1.0 + s).resample("ME").prod() - 1.0
    # Remove meses sem nenhuma observação real
    counts = s.resample("ME").count()
    monthly = monthly[counts > 0]
    monthly.index = _to_month_end_index(monthly.index)
    return monthly


def _monthly_pct_to_decimal(df: pd.DataFrame) -> pd.Series:
    """Converte série mensal em % (IPCA/IGP-M BCB) para decimal alinhado ao fim do mês."""
    s = df["valor"].astype(float).sort_index() / 100.0
    s.index = _to_month_end_index(s.index)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def _daily_price_to_monthly_return(series: pd.Series) -> pd.Series:
    """Converte série de preços/níveis diários para retorno mensal (último dia útil do mês)."""
    s = series.astype(float).sort_index()
    monthly_level = s.resample("ME").last().dropna()
    monthly_level.index = _to_month_end_index(monthly_level.index)
    ret = monthly_level.pct_change().dropna()
    return ret


def align_macro_monthly(
    bcb_data: dict[str, pd.DataFrame],
    janela_anos: int,
    end_date: date | None = None,
) -> pd.DataFrame:
    """Alinha CDI, Selic, IPCA, IGP-M e Dólar PTAX em uma grade mensal única sem NaNs."""
    required = ("cdi", "selic", "ipca", "igpm", "ptax")
    missing = [k for k in required if k not in bcb_data]
    if missing:
        raise ValueError(f"Séries BCB ausentes para alinhamento: {missing}")

    cdi_m = _compound_daily_rate_to_monthly(bcb_data["cdi"]).rename("cdi")
    selic_m = _compound_daily_rate_to_monthly(bcb_data["selic"]).rename("selic")
    ipca_m = _monthly_pct_to_decimal(bcb_data["ipca"]).rename("ipca")
    igpm_m = _monthly_pct_to_decimal(bcb_data["igpm"]).rename("igpm")

    ptax_daily = bcb_data["ptax"]["valor"].astype(float).sort_index()
    ptax_nivel = ptax_daily.resample("ME").last().dropna().rename("ptax_nivel")
    ptax_nivel.index = _to_month_end_index(ptax_nivel.index)
    ptax_var = ptax_nivel.pct_change().dropna().rename("ptax_var")

    macro = pd.concat([cdi_m, selic_m, ipca_m, igpm_m, ptax_nivel, ptax_var], axis=1, join="inner")
    macro = macro.sort_index()

    if end_date is not None:
        cutoff = pd.Timestamp(end_date).to_period("M").to_timestamp(how="end").normalize()
        macro = macro[macro.index <= cutoff]

    max_months = int(janela_anos) * 12
    if len(macro) > max_months:
        macro = macro.iloc[-max_months:]

    if macro.empty:
        raise ValueError("Alinhamento macroeconômico resultou em DataFrame vazio.")
    if not np.isfinite(macro.to_numpy(dtype=float)).all():
        raise ValueError("Série macroeconômica alinhada contém NaN ou Inf.")

    macro.index.name = "data"
    return macro


def align_all_assets(
    config: dict[str, Any],
    bcb_data: dict[str, pd.DataFrame],
    tesouro_data: dict[str, pd.DataFrame],
    market_data: dict[str, pd.DataFrame],
    manual_df: pd.DataFrame,
    end_date: date | None = None,
) -> dict[str, Any]:
    """Sincroniza macro, Tesouro, mercado (com conversão USD->BRL) e ativos manuais.

    Retorna:
      - macro_mensal: DataFrame mensal (até janela_anos * 12 meses) sem NaN/Inf.
      - retornos_individuais: dict[id_ativo, Series] com todo o histórico disponível na janela.
      - retornos_alinhados: DataFrame com a interseção comum de todos os ativos (zero NaN/Inf).
      - ativos_meta: dict[id_ativo, dict] com metadados completos de cada ativo.
    """
    janela_anos = int(config["janela_anos"])
    seed = int(config["monte_carlo"]["seed"])

    macro_mensal = align_macro_monthly(bcb_data, janela_anos=janela_anos, end_date=end_date)
    macro_idx = macro_mensal.index
    ptax_var = macro_mensal["ptax_var"]

    retornos_individuais: dict[str, pd.Series] = {}
    ativos_meta: dict[str, dict[str, Any]] = {}

    # 1. Tesouro Direto
    for item in config["tesouro_titulos"]:
        id_ativo = item["id_ativo"]
        if id_ativo not in tesouro_data:
            raise ValueError(f"Série do Tesouro ausente para '{id_ativo}'.")
        t_df = tesouro_data[id_ativo].copy()
        t_series = t_df["retorno_mensal"].astype(float)
        t_series.index = _to_month_end_index(pd.DatetimeIndex(t_series.index))
        t_series = t_series[~t_series.index.duplicated(keep="last")].sort_index()
        t_series = t_series.reindex(macro_idx).dropna()
        if t_series.empty or not np.isfinite(t_series.to_numpy(dtype=float)).all():
            raise ValueError(f"Série mensal inválida para título do Tesouro '{id_ativo}'.")
        t_series.name = id_ativo
        retornos_individuais[id_ativo] = t_series
        ativos_meta[id_ativo] = {
            "id_ativo": id_ativo,
            "nome": item["nome"],
            "classe": item["classe"],
            "moeda": "BRL",
            "liquidez_dias": int(item["liquidez_dias"]),
            "aliquota_ir": float(item["aliquota_ir"]),
            "origem": "TESOURO",
            "meses_historico": int(len(t_series)),
        }

    # 2. Mercado (Ações, ETFs, FIIs)
    for item in config["tickers_mercado"]:
        ticker = item["ticker"]
        id_ativo = ticker.replace(".SA", "")
        if ticker not in market_data:
            raise ValueError(f"Dados de mercado ausentes para '{ticker}'.")
        m_df = market_data[ticker]
        m_ret = _daily_price_to_monthly_return(m_df["adj_close"])
        m_ret = m_ret.reindex(macro_idx).dropna()

        # Conversão cambial USD -> BRL obrigatória quando moeda == "USD"
        if item["moeda"] == "USD":
            common = m_ret.index.intersection(ptax_var.index)
            m_ret = (1.0 + m_ret.loc[common]) * (1.0 + ptax_var.loc[common]) - 1.0

        if m_ret.empty or not np.isfinite(m_ret.to_numpy(dtype=float)).all():
            raise ValueError(f"Série mensal inválida para ativo de mercado '{ticker}'.")
        m_ret.name = id_ativo
        retornos_individuais[id_ativo] = m_ret
        ativos_meta[id_ativo] = {
            "id_ativo": id_ativo,
            "ticker": ticker,
            "nome": item["nome"],
            "classe": item["classe"],
            "moeda": item["moeda"],
            "liquidez_dias": int(item["liquidez_dias"]),
            "aliquota_ir": float(item["aliquota_ir"]),
            "origem": "MERCADO",
            "meses_historico": int(len(m_ret)),
        }

    # 3. Ativos Manuais (Imóveis, CDB, LCI etc.)
    manual_returns = generate_manual_monthly_returns(manual_df, macro_mensal, seed=seed)
    for _, row in manual_df.iterrows():
        id_ativo = str(row["id_ativo"])
        s = manual_returns[id_ativo]
        retornos_individuais[id_ativo] = s
        ativos_meta[id_ativo] = {
            "id_ativo": id_ativo,
            "nome": str(row["nome"]),
            "classe": str(row["classe"]),
            "moeda": "BRL",
            "liquidez_dias": int(row["liquidez_dias"]),
            "aliquota_ir": float(row["aliquota_ir"]),
            "origem": "MANUAL",
            "meses_historico": int(len(s)),
        }

    # 4. Matriz alinhada (interseção comum de todos os ativos, zero NaN/Inf)
    retornos_alinhados = pd.concat(retornos_individuais.values(), axis=1, join="inner").sort_index()
    retornos_alinhados.index.name = "data"
    if retornos_alinhados.empty:
        raise ValueError("Interseção mensal entre os ativos resultou vazia.")
    if not np.isfinite(retornos_alinhados.to_numpy(dtype=float)).all():
        raise ValueError("Matriz de retornos alinhados contém NaN ou Inf.")

    return {
        "macro_mensal": macro_mensal,
        "retornos_individuais": retornos_individuais,
        "retornos_alinhados": retornos_alinhados,
        "ativos_meta": ativos_meta,
    }
