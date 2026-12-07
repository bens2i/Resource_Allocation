"""Orquestrador principal do pipeline determinístico de Alocação, Risco e FIRE."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# Permite execução direta via `python src/main.py` sem precisar configurar PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics.fire_lifecycle import get_fire_lifecycle_config
from src.analytics.monte_carlo import run_monte_carlo_all_regimes
from src.analytics.optimizer import optimize_both_regimes
from src.analytics.returns import compute_macro_summary
from src.analytics.risk import compute_all_assets_metrics
from src.collectors.aligner import align_all_assets
from src.collectors.bcb_collector import collect_all_bcb
from src.collectors.manual_loader import load_manual_assets
from src.collectors.market_collector import collect_all_market
from src.collectors.tesouro_collector import collect_all_tesouro
from src.config_loader import get_project_root, load_config
from src.web.exporter import build_web_payload, export_outputs

logger = logging.getLogger(__name__)


def run_pipeline(root_dir: Path | None = None) -> dict:
    """Executa ponta a ponta: coleta -> alinhamento -> cálculos -> validações -> exportação."""
    root = Path(root_dir) if root_dir is not None else get_project_root()
    config_path = root / "config.yaml"
    manual_csv = root / "data" / "ativos_manuais.csv"
    cache_dir = root / "data" / "cache"
    csv_out = root / "output" / "resumo_metricas.csv"
    json_out = root / "docs" / "data.json"

    logger.info("1/6 Carregando e validando configuração (%s)...", config_path)
    config = load_config(config_path)
    if os.getenv("FORCE_REFRESH", "").strip().lower() in ("1", "true", "yes"):
        logger.info("FORCE_REFRESH ativo: forçando atualização incremental nas fontes externas (fallback de cache preservado).")
        config["cache_validade_horas"] = 0

    logger.info("2/6 Coletando séries históricas (BCB, Tesouro Transparente, yfinance e Manuais)...")
    bcb_data = collect_all_bcb(config, cache_dir=cache_dir)
    tesouro_data, imab_proxy_df, tesouro_snapshot = collect_all_tesouro(
        config, cache_dir=cache_dir, return_extras=True
    )
    market_data = collect_all_market(config, cache_dir=cache_dir)
    manual_df = load_manual_assets(manual_csv)

    logger.info("3/6 Alinhando séries na grade mensal de %d anos...", config["janela_anos"])
    aligned = align_all_assets(
        config=config,
        bcb_data=bcb_data,
        tesouro_data=tesouro_data,
        market_data=market_data,
        manual_df=manual_df,
        imab_proxy_df=imab_proxy_df,
        tesouro_snapshot=tesouro_snapshot,
    )
    macro_mensal = aligned["macro_mensal"]
    retornos_individuais = aligned["retornos_individuais"]
    retornos_alinhados = aligned["retornos_alinhados"]
    ativos_meta = aligned["ativos_meta"]

    logger.info("4/6 Calculando indicadores macro e métricas de risco/retorno por ativo...")
    macro_summary = compute_macro_summary(macro_mensal, bcb_data=bcb_data)
    metrics_df = compute_all_assets_metrics(
        retornos_individuais=retornos_individuais,
        macro_mensal=macro_mensal,
        ativos_meta=ativos_meta,
        include_extra_metrics=True,
    )

    logger.info("5/6 Otimizando portfólios (Com Imóveis vs. Sem Imóveis) e rodando Monte Carlo...")
    opt_results = optimize_both_regimes(
        retornos_alinhados=retornos_alinhados,
        macro_mensal=macro_mensal,
        ativos_meta=ativos_meta,
        retornos_individuais=retornos_individuais,
    )
    mc_cfg = config["monte_carlo"]
    monte_carlo_results = run_monte_carlo_all_regimes(
        real_returns_matrix=opt_results["real_returns_matrix"],
        opt_results=opt_results,
        n_simulacoes=int(mc_cfg["n_simulacoes"]),
        horizonte_anos=int(mc_cfg["horizonte_acumulacao_anos"]),
        seed=int(mc_cfg["seed"]),
    )
    fire_config = get_fire_lifecycle_config()

    imovel_rows = manual_df[manual_df["classe"] == "IMOVEL"]
    imovel_defaults = None
    if not imovel_rows.empty:
        r0 = imovel_rows.iloc[0]
        imovel_defaults = {
            "id_ativo": str(r0["id_ativo"]),
            "yield_aluguel_anual": float(r0["yield_aluguel_anual"]),
            "valorizacao_anual_estimada": float(r0["valorizacao_anual_estimada"]),
            "vacancia_ou_custos_anual": float(r0["vacancia_ou_custos_anual"]),
            "volatilidade_estimada": float(r0["volatilidade_estimada"]),
            "aliquota_ir": float(r0["aliquota_ir"]),
            "liquidez_dias": int(r0["liquidez_dias"]),
        }

    logger.info("6/6 Validando e exportando %s e %s...", csv_out, json_out)
    payload = build_web_payload(
        config=config,
        macro_summary=macro_summary,
        metrics_df=metrics_df,
        ativos_meta=ativos_meta,
        opt_results=opt_results,
        monte_carlo_results=monte_carlo_results,
        fire_config=fire_config,
        meses_alinhados=len(retornos_alinhados),
        macro_mensal=macro_mensal,
        retornos_individuais=retornos_individuais,
        tesouro_snapshot=tesouro_snapshot,
        imovel_defaults=imovel_defaults,
    )
    export_outputs(
        metrics_df=metrics_df,
        payload=payload,
        csv_output_path=csv_out,
        json_output_path=json_out,
    )

    logger.info(
        "Pipeline concluído com sucesso! %d ativos processados (%s a %s).",
        len(metrics_df),
        macro_summary["data_inicio"],
        macro_summary["data_fim"],
    )
    return payload


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run_pipeline()


if __name__ == "__main__":
    main()
