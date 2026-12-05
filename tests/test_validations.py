"""Testes de validação de integridade, guardrails e sanidade matemática (Seções 6 e 7)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.analytics.monte_carlo import run_monte_carlo_all_regimes
from src.analytics.optimizer import optimize_both_regimes
from src.analytics.risk import compute_all_assets_metrics
from src.collectors.aligner import align_all_assets
from src.collectors.bcb_collector import collect_all_bcb
from src.collectors.manual_loader import load_manual_assets
from src.collectors.market_collector import collect_all_market
from src.collectors.tesouro_collector import collect_all_tesouro
from src.config_loader import ALLOWED_CLASSES, get_project_root, load_config

FORBIDDEN_AI_TOKENS = (
    "google-genai",
    "google.genai",
    "openai",
    "anthropic",
    "langchain",
    "llama_index",
)


def test_zero_ai_llm_dependencies_in_repo():
    root = get_project_root()
    req_text = (root / "requirements.txt").read_text(encoding="utf-8").lower()
    for token in FORBIDDEN_AI_TOKENS:
        assert token not in req_text, f"Dependência proibida encontrada em requirements.txt: {token}"

    for py_file in (root / "src").rglob("*.py"):
        content = py_file.read_text(encoding="utf-8").lower()
        for token in FORBIDDEN_AI_TOKENS:
            assert token not in content, f"Referência proibida '{token}' em {py_file}"


def test_manual_csv_schema_integrity():
    root = get_project_root()
    df = load_manual_assets(root / "data" / "ativos_manuais.csv")
    assert not df.isna().any().any()
    assert set(df["classe"]).issubset(ALLOWED_CLASSES)
    assert df["id_ativo"].is_unique


def test_end_to_end_cached_data_sanity_and_portfolio_weights():
    root = get_project_root()
    cache_dir = root / "data" / "cache"
    # Só executa validação completa com dados reais se o cache local já tiver sido populado
    if not (cache_dir / "bcb_cdi.csv").exists():
        return

    cfg = load_config(root / "config.yaml")
    bcb = collect_all_bcb(cfg, cache_dir=cache_dir)
    tesouro = collect_all_tesouro(cfg, cache_dir=cache_dir)
    market = collect_all_market(cfg, cache_dir=cache_dir)
    manual_df = load_manual_assets(root / "data" / "ativos_manuais.csv")

    aligned = align_all_assets(cfg, bcb, tesouro, market, manual_df)
    assert np.isfinite(aligned["macro_mensal"].to_numpy(dtype=float)).all()
    assert np.isfinite(aligned["retornos_alinhados"].to_numpy(dtype=float)).all()

    metrics_df = compute_all_assets_metrics(
        aligned["retornos_individuais"],
        aligned["macro_mensal"],
        aligned["ativos_meta"],
    )
    num_cols = [c for c in metrics_df.columns if c not in ("id_ativo", "nome", "classe")]
    assert np.isfinite(metrics_df[num_cols].to_numpy(dtype=float)).all()

    opt = optimize_both_regimes(
        aligned["retornos_alinhados"],
        aligned["macro_mensal"],
        aligned["ativos_meta"],
    )
    for regime in ("com_imoveis", "sem_imoveis"):
        corr = np.array(opt[regime]["matriz_correlacao"]["valores"])
        assert np.isfinite(corr).all()
        for nome_cart, cart in opt[regime]["carteiras"].items():
            pesos = cart["pesos"]
            assert abs(sum(pesos.values()) - 1.0) < 1e-6, f"Pesos {regime}/{nome_cart}"
            assert all(w >= 0.0 for w in pesos.values())
            if regime == "sem_imoveis":
                for aid, w_val in pesos.items():
                    if aligned["ativos_meta"][aid]["classe"] == "IMOVEL":
                        assert w_val == 0.0

    mc = run_monte_carlo_all_regimes(
        opt["real_returns_matrix"],
        opt,
        n_simulacoes=300,
        horizonte_anos=10,
        seed=42,
    )
    for regime in ("com_imoveis", "sem_imoveis"):
        for nome_cart in ("conservadora", "equilibrada", "arrojada"):
            p50 = mc[regime][nome_cart]["percentis"]["p50"]
            assert np.isfinite(p50).all()


def test_exported_artifacts_valid_json_and_csv():
    import json
    import pandas as pd
    from src.analytics.risk import RESUMO_METRICAS_COLUMNS

    root = get_project_root()
    csv_path = root / "output" / "resumo_metricas.csv"
    json_path = root / "docs" / "data.json"
    if not (csv_path.exists() and json_path.exists()):
        return

    df = pd.read_csv(csv_path, encoding="utf-8")
    assert list(df.columns) == list(RESUMO_METRICAS_COLUMNS)
    assert len(df) >= 10
    num_cols = [c for c in RESUMO_METRICAS_COLUMNS if c not in ("id_ativo", "nome", "classe")]
    assert np.isfinite(df[num_cols].to_numpy(dtype=float)).all()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    for key in ("metadata", "macro", "tesouro_hoje", "ativos", "regimes", "fire_config"):
        assert key in payload
    assert len(payload["tesouro_hoje"]) >= 3
    ativos_map = {a["id_ativo"]: a for a in payload["ativos"]}
    assert all(a["classe"] != "ACOES" for a in payload["ativos"])
    assert ativos_map["IMAB11"]["meses_historico"] >= 120
    assert "nota_metodologica" in ativos_map["IMAB11"]
    assert "TESOURO_IPCA_MEDIO" in ativos_map and "TESOURO_IPCA_LONGO" in ativos_map

    assert set(payload["regimes"].keys()) == {"com_imoveis", "sem_imoveis"}
    for regime in ("com_imoveis", "sem_imoveis"):
        reg = payload["regimes"][regime]
        assert set(reg["carteiras"].keys()) == {"conservadora", "equilibrada", "arrojada"}
        assert set(reg["monte_carlo"].keys()) == {"conservadora", "equilibrada", "arrojada"}
        assert set(reg["otimizacoes_por_indice"].keys()) == {
            "omega",
            "sharpe",
            "sortino",
            "treynor",
            "modigliani",
        }
        assert reg.get("otimo_irrestrito_sharpe") is not None
        assert "mu_mensal_map" in reg and len(reg["mu_mensal_map"]) == len(reg["ativos_elegiveis"])
        assert "cov_mensal" in reg and len(reg["cov_mensal"]) == len(reg["ativos_elegiveis"])
        ativos_classe = {a["id_ativo"]: a["classe"] for a in payload["ativos"]}
        for nome_cart, cart in reg["carteiras"].items():
            pesos = cart["pesos"]
            assert abs(sum(pesos.values()) - 1.0) < 1e-6
            assert all(w >= 0.0 for w in pesos.values())
            priv_sum = sum(w for aid, w in pesos.items() if ativos_classe.get(aid) == "RENDA_FIXA_CDI")
            assert priv_sum <= 0.205, f"Crédito privado excedeu teto de 20% em {regime}/{nome_cart}: {priv_sum}"
            if regime == "sem_imoveis":
                assert pesos.get("IMOVEL_RESIDENCIAL", 0.0) == 0.0
