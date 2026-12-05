"""Testes unitários para config_loader, coletores (BCB, Tesouro, Mercado, Manuais) e aligner."""

from __future__ import annotations

import logging
import os
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.collectors.aligner import align_all_assets, align_macro_monthly
from src.collectors.bcb_collector import fetch_bcb_series
from src.collectors.manual_loader import generate_manual_monthly_returns, load_manual_assets
from src.collectors.market_collector import fetch_market_ticker
from src.collectors.tesouro_collector import (
    build_tesouro_monthly_series,
    collect_all_tesouro,
)
from src.config_loader import get_project_root, load_config, validate_config


# ---------------------------------------------------------------------------
# Helpers sintéticos determinísticos
# ---------------------------------------------------------------------------
def _make_daily_bcb_df(start: str, end: str, value: float) -> pd.DataFrame:
    idx = pd.bdate_range(start=start, end=end)
    return pd.DataFrame({"valor": np.full(len(idx), value, dtype=float)}, index=idx)


def _make_monthly_bcb_df(start: str, end: str, value: float) -> pd.DataFrame:
    idx = pd.date_range(start=start, end=end, freq="MS")
    return pd.DataFrame({"valor": np.full(len(idx), value, dtype=float)}, index=idx)


def _make_ptax_df(start: str, end: str) -> pd.DataFrame:
    idx = pd.bdate_range(start=start, end=end)
    vals = np.linspace(3.5, 5.5, len(idx))
    return pd.DataFrame({"valor": vals}, index=idx)


def _make_tesouro_raw_df() -> pd.DataFrame:
    """Cria CSV sintético no formato do Tesouro Transparente com rolagem de vencimentos."""
    dates = pd.date_range("2020-01-31", "2024-12-31", freq="ME")
    rows = []
    # Dois vencimentos de Tesouro IPCA+ com preços diferentes (1000 vs 2500),
    # mas mesma taxa de crescimento mensal de +1%, para validar ausência de salto na rolagem.
    for idx_i, dt in enumerate(dates):
        if dt <= pd.Timestamp("2022-06-30"):
            pu_old = 1000.0 * (1.01 ** idx_i)
            rows.append(
                {
                    "Tipo Titulo": "Tesouro IPCA+",
                    "Data Vencimento": "15/08/2026",
                    "Data Base": dt.strftime("%d/%m/%Y"),
                    "Taxa Compra Manha": "5,50",
                    "Taxa Venda Manha": "5,62",
                    "PU Compra Manha": f"{pu_old:.2f}".replace(".", ","),
                    "PU Venda Manha": f"{pu_old:.2f}".replace(".", ","),
                    "PU Base Manha": f"{pu_old:.2f}".replace(".", ","),
                }
            )
        if dt >= pd.Timestamp("2022-01-31"):
            pu_new = 2500.0 * (1.01 ** idx_i)
            rows.append(
                {
                    "Tipo Titulo": "Tesouro IPCA+",
                    "Data Vencimento": "15/05/2035",
                    "Data Base": dt.strftime("%d/%m/%Y"),
                    "Taxa Compra Manha": "6,00",
                    "Taxa Venda Manha": "6,12",
                    "PU Compra Manha": f"{pu_new:.2f}".replace(".", ","),
                    "PU Venda Manha": f"{pu_new:.2f}".replace(".", ","),
                    "PU Base Manha": f"{pu_new:.2f}".replace(".", ","),
                }
            )
        # Título com juros semestrais (deve ser ignorado pelo filtro exato de Tesouro IPCA+)
        rows.append(
            {
                "Tipo Titulo": "Tesouro IPCA+ com Juros Semestrais",
                "Data Vencimento": "15/05/2035",
                "Data Base": dt.strftime("%d/%m/%Y"),
                "Taxa Compra Manha": "6,20",
                "Taxa Venda Manha": "6,32",
                "PU Compra Manha": "4000,00",
                "PU Venda Manha": "4000,00",
                "PU Base Manha": "4000,00",
            }
        )
        # Tesouro Selic
        pu_selic = 10000.0 * (1.008 ** idx_i)
        rows.append(
            {
                "Tipo Titulo": "Tesouro Selic",
                "Data Vencimento": "01/03/2029",
                "Data Base": dt.strftime("%d/%m/%Y"),
                "Taxa Compra Manha": "0,10",
                "Taxa Venda Manha": "0,12",
                "PU Compra Manha": f"{pu_selic:.2f}".replace(".", ","),
                "PU Venda Manha": f"{pu_selic:.2f}".replace(".", ","),
                "PU Base Manha": f"{pu_selic:.2f}".replace(".", ","),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Config Loader
# ---------------------------------------------------------------------------
def test_load_real_config():
    cfg = load_config(get_project_root() / "config.yaml")
    assert cfg["janela_anos"] == 10
    assert cfg["moeda_base"] == "BRL"
    assert set(cfg["bcb_series"].keys()) == {"cdi", "selic", "ipca", "igpm", "ptax"}
    assert len(cfg["tesouro_titulos"]) >= 3
    assert len(cfg["tickers_mercado"]) >= 6


def test_validate_config_rejects_invalid_class():
    cfg = load_config(get_project_root() / "config.yaml")
    cfg["tickers_mercado"][0]["classe"] = "CRIPTO_FORA_LISTA"
    with pytest.raises(ValueError, match="Classe inválida"):
        validate_config(cfg)


# ---------------------------------------------------------------------------
# 2. Manual Loader
# ---------------------------------------------------------------------------
def test_load_real_manual_assets():
    df = load_manual_assets(get_project_root() / "data" / "ativos_manuais.csv")
    assert len(df) >= 3
    assert "IMOVEL_RESIDENCIAL" in set(df["id_ativo"])
    assert "CDB_100_CDI" in set(df["id_ativo"])
    assert "LCI_IPCA_MAIS" in set(df["id_ativo"])


def test_manual_loader_rejects_invalid_class_and_nulls(tmp_path: Path):
    bad_csv = tmp_path / "ativos_bad.csv"
    bad_csv.write_text(
        "id_ativo,nome,classe,tipo_retorno,taxa_anual_ou_spread,yield_aluguel_anual,"
        "valorizacao_anual_estimada,vacancia_ou_custos_anual,volatilidade_estimada,"
        "liquidez_dias,aliquota_ir\n"
        "ATIVO_1,Teste,CLASSE_INVALIDA,FIXO_ANUAL,0.1,0,0,0,0,1,0.15\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Lista Fechada"):
        load_manual_assets(bad_csv)

    null_csv = tmp_path / "ativos_null.csv"
    null_csv.write_text(
        "id_ativo,nome,classe,tipo_retorno,taxa_anual_ou_spread,yield_aluguel_anual,"
        "valorizacao_anual_estimada,vacancia_ou_custos_anual,volatilidade_estimada,"
        "liquidez_dias,aliquota_ir\n"
        "ATIVO_1,Teste,IMOVEL,IMOVEL_ALUGUEL,,0.05,0.04,0.01,0.08,180,0.15\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Valores nulos"):
        load_manual_assets(null_csv)


def test_generate_manual_monthly_returns_all_types_and_volatility():
    idx = pd.date_range("2015-01-31", periods=120, freq="ME")
    macro = pd.DataFrame(
        {
            "cdi": np.full(120, 0.008),
            "selic": np.full(120, 0.008),
            "ipca": np.full(120, 0.004),
            "igpm": np.full(120, 0.005),
            "ptax_nivel": np.linspace(3.0, 5.0, 120),
            "ptax_var": np.full(120, 0.004),
        },
        index=idx,
    )
    manual_df = pd.DataFrame(
        [
            {
                "id_ativo": "IMOVEL_TESTE",
                "nome": "Imóvel Teste",
                "classe": "IMOVEL",
                "tipo_retorno": "IMOVEL_ALUGUEL",
                "taxa_anual_ou_spread": 0.0,
                "yield_aluguel_anual": 0.055,
                "valorizacao_anual_estimada": 0.04,
                "vacancia_ou_custos_anual": 0.015,
                "volatilidade_estimada": 0.08,
                "liquidez_dias": 180,
                "aliquota_ir": 0.15,
            },
            {
                "id_ativo": "CDB_TESTE",
                "nome": "CDB 100% CDI",
                "classe": "RENDA_FIXA_CDI",
                "tipo_retorno": "INDEXADO_CDI",
                "taxa_anual_ou_spread": 1.0,
                "yield_aluguel_anual": 0.0,
                "valorizacao_anual_estimada": 0.0,
                "vacancia_ou_custos_anual": 0.0,
                "volatilidade_estimada": 0.0,
                "liquidez_dias": 1,
                "aliquota_ir": 0.15,
            },
            {
                "id_ativo": "LCI_TESTE",
                "nome": "LCI IPCA+6%",
                "classe": "RENDA_FIXA_CDI",
                "tipo_retorno": "INDEXADO_IPCA",
                "taxa_anual_ou_spread": 0.06,
                "yield_aluguel_anual": 0.0,
                "valorizacao_anual_estimada": 0.0,
                "vacancia_ou_custos_anual": 0.0,
                "volatilidade_estimada": 0.02,
                "liquidez_dias": 90,
                "aliquota_ir": 0.0,
            },
        ]
    )
    res1 = generate_manual_monthly_returns(manual_df, macro, seed=42)
    res2 = generate_manual_monthly_returns(manual_df, macro, seed=42)

    assert np.allclose(res1["IMOVEL_TESTE"].values, res2["IMOVEL_TESTE"].values)
    vol_imovel = float(res1["IMOVEL_TESTE"].std(ddof=1) * np.sqrt(12.0))
    assert abs(vol_imovel - 0.08) < 1e-4
    assert np.allclose(res1["CDB_TESTE"].values, 0.008)
    assert np.isfinite(res1["LCI_TESTE"].values).all()


# ---------------------------------------------------------------------------
# 3. BCB Collector (chunking 10y, cache incremental, fallback e erro explícito)
# ---------------------------------------------------------------------------
def test_bcb_collector_chunking_cache_and_fallback(tmp_path: Path, caplog):
    session = MagicMock()
    calls = []

    def fake_get(url, params=None, headers=None, timeout=30):
        calls.append((params["dataInicial"], params["dataFinal"]))
        resp = MagicMock()
        resp.status_code = 200
        start_dt = pd.to_datetime(params["dataInicial"], format="%d/%m/%Y")
        end_dt = pd.to_datetime(params["dataFinal"], format="%d/%m/%Y")
        dates = pd.date_range(start_dt, end_dt, freq="MS")
        resp.json.return_value = [
            {"data": d.strftime("%d/%m/%Y"), "valor": "0.50"} for d in dates
        ]
        return resp

    session.get.side_effect = fake_get

    # 1) Primeira coleta (10 anos) deve fatiar em >= 2 chunks e gravar cache
    df1 = fetch_bcb_series(
        nome="ipca",
        codigo=433,
        janela_anos=10,
        cache_dir=tmp_path,
        cache_validade_horas=24.0,
        end_date=date(2025, 12, 31),
        session=session,
    )
    assert len(calls) >= 2
    assert len(df1) >= 120
    cache_file = tmp_path / "bcb_ipca.csv"
    assert cache_file.exists()

    # 2) Segunda coleta dentro da validade usa cache sem chamar API
    calls.clear()
    df2 = fetch_bcb_series(
        nome="ipca",
        codigo=433,
        janela_anos=10,
        cache_dir=tmp_path,
        cache_validade_horas=24.0,
        end_date=date(2025, 12, 31),
        session=session,
    )
    assert len(calls) == 0
    assert len(df2) == len(df1)

    # 3) Expira cache e simula HTTP 500 -> deve fazer fallback para cache com WARNING
    old_mtime = cache_file.stat().st_mtime - 48 * 3600
    os.utime(cache_file, (old_mtime, old_mtime))

    fail_session = MagicMock()
    fail_resp = MagicMock()
    fail_resp.status_code = 500
    fail_session.get.return_value = fail_resp

    with caplog.at_level(logging.WARNING):
        df3 = fetch_bcb_series(
            nome="ipca",
            codigo=433,
            janela_anos=10,
            cache_dir=tmp_path,
            cache_validade_horas=24.0,
            end_date=date(2025, 12, 31),
            session=fail_session,
        )
    assert len(df3) == len(df1)
    assert any("cache válido" in rec.message.lower() for rec in caplog.records)

    # 4) Sem cache e API com erro -> deve levantar RuntimeError explícito
    with pytest.raises(RuntimeError, match="não existe cache válido"):
        fetch_bcb_series(
            nome="cdi",
            codigo=12,
            janela_anos=10,
            cache_dir=tmp_path,
            cache_validade_horas=24.0,
            end_date=date(2025, 12, 31),
            session=fail_session,
        )


# ---------------------------------------------------------------------------
# 4. Tesouro Collector (chain-linked, cache e fallback)
# ---------------------------------------------------------------------------
def test_tesouro_chain_linked_no_roll_jump_and_fallback(tmp_path: Path, caplog):
    raw_df = _make_tesouro_raw_df()
    series_ipca = build_tesouro_monthly_series(
        raw_df=raw_df,
        tipo_titulo="Tesouro IPCA+",
        id_ativo="TESOURO_IPCA_LONGO",
        janela_anos=10,
        end_date=date(2024, 12, 31),
    )
    # Todos os retornos mensais devem ficar em ~1% sem salto na transição de 2022
    assert len(series_ipca) >= 50
    assert np.allclose(series_ipca["retorno_mensal"].values, 0.01, atol=1e-4)

    cfg = {
        "janela_anos": 10,
        "cache_validade_horas": 24,
        "tesouro_titulos": [
            {"id_ativo": "TESOURO_SELIC", "tipo_titulo": "Tesouro Selic"},
            {"id_ativo": "TESOURO_IPCA_LONGO", "tipo_titulo": "Tesouro IPCA+"},
        ],
    }

    with patch("src.collectors.tesouro_collector.download_tesouro_raw_csv", return_value=raw_df):
        out1 = collect_all_tesouro(cfg, cache_dir=tmp_path, end_date=date(2024, 12, 31))
    assert set(out1.keys()) == {"TESOURO_SELIC", "TESOURO_IPCA_LONGO"}

    # Expira caches e força falha no download -> fallback com WARNING
    for item in cfg["tesouro_titulos"]:
        cpath = tmp_path / f"tesouro_{item['id_ativo']}.csv"
        old = cpath.stat().st_mtime - 72 * 3600
        os.utime(cpath, (old, old))

    with (
        patch(
            "src.collectors.tesouro_collector.download_tesouro_raw_csv",
            side_effect=RuntimeError("HTTP 503"),
        ),
        caplog.at_level(logging.WARNING),
    ):
        out2 = collect_all_tesouro(cfg, cache_dir=tmp_path, end_date=date(2024, 12, 31))
    assert len(out2["TESOURO_IPCA_LONGO"]) == len(out1["TESOURO_IPCA_LONGO"])
    assert any("cache válido" in rec.message.lower() for rec in caplog.records)

    # Sem cache -> erro explícito
    with patch(
        "src.collectors.tesouro_collector.download_tesouro_raw_csv",
        side_effect=RuntimeError("HTTP 503"),
    ):
        with pytest.raises(RuntimeError, match="não há cache válido"):
            collect_all_tesouro(cfg, cache_dir=tmp_path / "empty", end_date=date(2024, 12, 31))


# ---------------------------------------------------------------------------
# 5. Market Collector (yfinance mock, incremental e fallback)
# ---------------------------------------------------------------------------
def test_market_collector_incremental_and_fallback(tmp_path: Path, caplog):
    idx = pd.bdate_range("2020-01-02", "2024-12-30")
    cols = pd.MultiIndex.from_tuples([("Adj Close", "BOVA11.SA"), ("Close", "BOVA11.SA")])
    mock_df = pd.DataFrame(
        np.column_stack([np.linspace(100, 140, len(idx)), np.linspace(100, 140, len(idx))]),
        index=idx,
        columns=cols,
    )

    with patch("src.collectors.market_collector.yf.download", return_value=mock_df):
        df1 = fetch_market_ticker(
            ticker="BOVA11.SA",
            janela_anos=5,
            cache_dir=tmp_path,
            cache_validade_horas=24,
            end_date=date(2024, 12, 31),
        )
    assert len(df1) == len(idx)
    cache_file = tmp_path / "market_BOVA11_SA.csv"
    assert cache_file.exists()

    # Expira cache e simula falha -> fallback
    old = cache_file.stat().st_mtime - 72 * 3600
    os.utime(cache_file, (old, old))
    with (
        patch("src.collectors.market_collector.yf.download", side_effect=RuntimeError("timeout")),
        caplog.at_level(logging.WARNING),
    ):
        df2 = fetch_market_ticker(
            ticker="BOVA11.SA",
            janela_anos=5,
            cache_dir=tmp_path,
            cache_validade_horas=24,
            end_date=date(2024, 12, 31),
        )
    assert len(df2) == len(df1)
    assert any("cache válido" in rec.message.lower() for rec in caplog.records)

    # Sem cache -> erro explícito
    with patch("src.collectors.market_collector.yf.download", return_value=pd.DataFrame()):
        with pytest.raises(RuntimeError, match="não existe cache válido"):
            fetch_market_ticker(
                ticker="SMAL11.SA",
                janela_anos=5,
                cache_dir=tmp_path,
                cache_validade_horas=24,
                end_date=date(2024, 12, 31),
            )


# ---------------------------------------------------------------------------
# 6. Aligner (grade mensal 10 anos, conversão USD->BRL e zero NaN/Inf)
# ---------------------------------------------------------------------------
def test_aligner_10y_grid_and_usd_conversion():
    bcb_data = {
        "cdi": _make_daily_bcb_df("2014-10-01", "2024-12-31", 0.04),
        "selic": _make_daily_bcb_df("2014-10-01", "2024-12-31", 0.04),
        "ipca": _make_monthly_bcb_df("2014-10-01", "2024-12-01", 0.45),
        "igpm": _make_monthly_bcb_df("2014-10-01", "2024-12-01", 0.50),
        "ptax": _make_ptax_df("2014-10-01", "2024-12-31"),
    }
    macro = align_macro_monthly(bcb_data, janela_anos=10, end_date=date(2024, 12, 31))
    assert len(macro) == 120
    assert np.isfinite(macro.to_numpy(dtype=float)).all()

    # Monta cenário com 1 Tesouro (120m), 1 ETF BRL (120m), 1 ETF USD (60m) e 1 Imóvel manual
    m_idx_full = pd.bdate_range("2014-11-01", "2024-12-31")
    m_idx_short = pd.bdate_range("2019-11-01", "2024-12-31")
    market_data = {
        "BOVA11.SA": pd.DataFrame({"adj_close": np.linspace(50, 130, len(m_idx_full))}, index=m_idx_full),
        "SPY": pd.DataFrame({"adj_close": np.linspace(300, 600, len(m_idx_short))}, index=m_idx_short),
    }
    tesouro_data = {
        "TESOURO_SELIC": pd.DataFrame(
            {"retorno_mensal": np.full(120, 0.008), "indice_pu": 100.0, "taxa_media": 0.1},
            index=macro.index,
        )
    }
    manual_df = load_manual_assets(get_project_root() / "data" / "ativos_manuais.csv")
    cfg = {
        "janela_anos": 10,
        "monte_carlo": {"seed": 42},
        "tesouro_titulos": [
            {
                "id_ativo": "TESOURO_SELIC",
                "tipo_titulo": "Tesouro Selic",
                "nome": "Tesouro Selic (LFT)",
                "classe": "TESOURO_DIRETO",
                "liquidez_dias": 1,
                "aliquota_ir": 0.15,
            }
        ],
        "tickers_mercado": [
            {
                "ticker": "BOVA11.SA",
                "nome": "ETF Ibovespa",
                "classe": "ETF_BRASIL",
                "moeda": "BRL",
                "liquidez_dias": 2,
                "aliquota_ir": 0.15,
            },
            {
                "ticker": "SPY",
                "nome": "S&P 500 USD",
                "classe": "ETF_INTERNACIONAL",
                "moeda": "USD",
                "liquidez_dias": 2,
                "aliquota_ir": 0.15,
            },
        ],
    }

    aligned = align_all_assets(
        config=cfg,
        bcb_data=bcb_data,
        tesouro_data=tesouro_data,
        market_data=market_data,
        manual_df=manual_df,
        end_date=date(2024, 12, 31),
    )

    assert len(aligned["macro_mensal"]) == 120
    assert aligned["ativos_meta"]["BOVA11"]["meses_historico"] == 120
    assert aligned["ativos_meta"]["SPY"]["meses_historico"] == 61
    assert len(aligned["retornos_alinhados"]) == 61
    assert np.isfinite(aligned["retornos_alinhados"].to_numpy(dtype=float)).all()

    # Confirma fórmula exata de conversão cambial USD -> BRL para SPY
    spy_monthly_usd = (
        market_data["SPY"]["adj_close"]
        .resample("ME")
        .last()
        .pct_change()
        .dropna()
    )
    spy_monthly_usd.index = spy_monthly_usd.index.to_period("M").to_timestamp(how="end").normalize()
    common = spy_monthly_usd.index.intersection(macro.index)
    expected_brl = (1.0 + spy_monthly_usd.loc[common]) * (1.0 + macro.loc[common, "ptax_var"]) - 1.0
    assert np.allclose(aligned["retornos_individuais"]["SPY"].loc[common].values, expected_brl.values)
