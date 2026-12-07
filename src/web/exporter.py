"""Validação final e exportação de docs/data.json, docs/data.js e output/resumo_metricas.csv."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.risk import RESUMO_METRICAS_COLUMNS


def _assert_no_nan_or_inf(obj: Any, path: str = "root") -> None:
    """Valida recursivamente ausência absoluta de NaN, Inf ou -Inf no payload JSON."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Valor não finito ({obj}) encontrado em {path}.")
    elif isinstance(obj, (np.floating, np.integer)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Valor numérico não finito ({obj}) encontrado em {path}.")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_inf(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_no_nan_or_inf(item, f"{path}[{i}]")


def _validate_portfolio_regimes(
    opt_results: dict[str, Any],
    ativos_meta: dict[str, dict[str, Any]],
) -> None:
    """Valida pesos em ambos os regimes conforme Seção 6 do GEMINI.md."""
    for regime in ("com_imoveis", "sem_imoveis"):
        if regime not in opt_results:
            raise ValueError(f"Regime obrigatório ausente: {regime}")
        carteiras = opt_results[regime]["carteiras"]
        for nome_cart, cart in carteiras.items():
            pesos = cart["pesos"]
            soma = sum(float(v) for v in pesos.values())
            if abs(soma - 1.0) >= 1e-6:
                raise ValueError(f"Soma de pesos inválida em {regime}.{nome_cart}: {soma}")
            if any(float(v) < 0.0 for v in pesos.values()):
                raise ValueError(f"Peso negativo detectado em {regime}.{nome_cart}.")
            if regime == "sem_imoveis":
                for aid, w_val in pesos.items():
                    if ativos_meta[aid]["classe"] == "IMOVEL" and float(w_val) != 0.0:
                        raise ValueError(
                            f"Ativo IMOVEL '{aid}' possui peso {w_val} != 0 no cenário Sem Imóveis."
                        )


def build_web_payload(
    config: dict[str, Any],
    macro_summary: dict[str, Any],
    metrics_df: pd.DataFrame,
    ativos_meta: dict[str, dict[str, Any]],
    opt_results: dict[str, Any],
    monte_carlo_results: dict[str, Any],
    fire_config: dict[str, Any],
    meses_alinhados: int,
    macro_mensal: pd.DataFrame | None = None,
    retornos_individuais: dict[str, pd.Series] | None = None,
    tesouro_snapshot: list[dict[str, Any]] | None = None,
    imovel_defaults: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Monta e valida o payload JSON completo para a interface web estática."""
    _validate_portfolio_regimes(opt_results, ativos_meta)

    extra_cols = [c for c in ("omega_ratio", "lpm1_aa", "beta_ibov", "treynor_ratio", "modigliani_m2") if c in metrics_df.columns]
    ativos_records = metrics_df[list(RESUMO_METRICAS_COLUMNS) + extra_cols].to_dict(orient="records")
    # Garante tipos nativos Python e anexa metadados extras (IR, taxa hoje, nota metodológica)
    for rec in ativos_records:
        for k, v in list(rec.items()):
            if isinstance(v, (np.floating,)):
                rec[k] = float(v)
            elif isinstance(v, (np.integer,)):
                rec[k] = int(v)
        aid = rec["id_ativo"]
        meta_a = ativos_meta[aid]
        rec["aliquota_ir"] = float(meta_a["aliquota_ir"])
        if meta_a.get("cotacao_atual") is not None:
            rec["cotacao_atual"] = round(float(meta_a["cotacao_atual"]), 2)
        if meta_a.get("cotacao_data_ref"):
            rec["cotacao_data_ref"] = str(meta_a["cotacao_data_ref"])
        if meta_a.get("titulo_ref_hoje"):
            rec["titulo_ref_hoje"] = str(meta_a["titulo_ref_hoje"])
        if meta_a.get("taxa_hoje"):
            rec["taxa_hoje"] = str(meta_a["taxa_hoje"])
        if meta_a.get("nota_metodologica"):
            rec["nota_metodologica"] = str(meta_a["nota_metodologica"])

    regimes_payload: dict[str, Any] = {}
    for regime in ("com_imoveis", "sem_imoveis"):
        reg = opt_results[regime]
        cov_mat = reg.get("cov_mensal_matrix")
        mu_map = reg.get("mu_mensal_map")
        mc_reg = monte_carlo_results[regime]
        mc_default = {k: v for k, v in mc_reg.items() if k != "_por_indice"}
        mc_por_indice = mc_reg.get("_por_indice", {})
        regimes_payload[regime] = {
            "ativos_elegiveis": reg["ativos_elegiveis"],
            "rf_real_aa": float(reg["rf_real_aa"]),
            "teto_credito_privado": float(reg.get("teto_credito_privado", 0.20)),
            "otimo_irrestrito_sharpe": reg.get("otimo_irrestrito_sharpe"),
            "mu_mensal_map": {k: float(v) for k, v in mu_map.items()} if mu_map else {},
            "cov_mensal": cov_mat.tolist() if cov_mat is not None else [],
            "carteiras": reg["carteiras"],
            "otimizacoes_por_indice": reg.get("otimizacoes_por_indice", {}),
            "fronteira_eficiente": reg["fronteira_eficiente"],
            "fronteira_teorica": reg.get("fronteira_teorica", []),
            "matriz_correlacao": reg["matriz_correlacao"],
            "monte_carlo": mc_default,
            "monte_carlo_por_indice": mc_por_indice,
        }

    series_mensais: dict[str, Any] | None = None
    if macro_mensal is not None and retornos_individuais is not None:
        datas = [str(d.date()) for d in macro_mensal.index]
        ativos_series: dict[str, list[float | None]] = {}
        for aid, s in retornos_individuais.items():
            reindexed = s.reindex(macro_mensal.index)
            ativos_series[aid] = [
                None if pd.isna(val) else round(float(val), 8) for val in reindexed.values
            ]
        series_mensais = {
            "datas": datas,
            "cdi": [round(float(v), 8) for v in macro_mensal["cdi"].values],
            "ipca": [round(float(v), 8) for v in macro_mensal["ipca"].values],
            "ativos": ativos_series,
        }

    payload: dict[str, Any] = {
        "metadata": {
            "atualizado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "janela_anos": int(config["janela_anos"]),
            "moeda_base": str(config["moeda_base"]),
            "data_inicio_macro": str(macro_summary["data_inicio"]),
            "data_fim_macro": str(macro_summary["data_fim"]),
            "meses_macro": int(macro_summary["meses_macro"]),
            "meses_alinhados_portfolio": int(meses_alinhados),
            "n_simulacoes_mc": int(config["monte_carlo"]["n_simulacoes"]),
            "horizonte_mc_anos": int(config["monte_carlo"]["horizonte_acumulacao_anos"]),
            "seed": int(config["monte_carlo"]["seed"]),
        },
        "macro": macro_summary,
        "tesouro_hoje": tesouro_snapshot or [],
        "imovel_defaults": imovel_defaults
        or {
            "yield_aluguel_anual": 0.055,
            "valorizacao_anual_estimada": 0.04,
            "vacancia_ou_custos_anual": 0.015,
            "volatilidade_estimada": 0.08,
            "aliquota_ir": 0.15,
            "liquidez_dias": 180,
        },
        "ativos": ativos_records,
        "series_mensais": series_mensais,
        "regimes": regimes_payload,
        "fire_config": fire_config,
    }

    _assert_no_nan_or_inf(payload)
    return payload


def export_outputs(
    metrics_df: pd.DataFrame,
    payload: dict[str, Any],
    csv_output_path: Path,
    json_output_path: Path,
) -> None:
    """Exporta output/resumo_metricas.csv, docs/data.json e fallback docs/data.js (file://)."""
    if list(metrics_df.columns) != list(RESUMO_METRICAS_COLUMNS):
        missing = [c for c in RESUMO_METRICAS_COLUMNS if c not in metrics_df.columns]
        if missing:
            raise ValueError(f"Colunas ausentes em resumo_metricas.csv: {missing}")

    num_cols = [c for c in RESUMO_METRICAS_COLUMNS if c not in ("id_ativo", "nome", "classe")]
    if not np.isfinite(metrics_df[num_cols].to_numpy(dtype=float)).all():
        raise ValueError("resumo_metricas.csv contém NaN ou Inf.")

    _assert_no_nan_or_inf(payload)

    csv_path = Path(csv_output_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df[list(RESUMO_METRICAS_COLUMNS)].to_csv(csv_path, index=False, encoding="utf-8")

    json_path = Path(json_output_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    json_path.write_text(json_text, encoding="utf-8")

    # Fallback estático para abertura direta via file:// no navegador local
    js_fallback_path = json_path.with_name("data.js")
    js_fallback_path.write_text(
        f"// Gerado automaticamente a partir de data.json para suporte offline (file://)\n"
        f"window.__DASHBOARD_DATA__ = {json_text};\n",
        encoding="utf-8",
    )
