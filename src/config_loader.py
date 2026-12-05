"""Carregamento e validação do arquivo config.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ALLOWED_CLASSES: frozenset[str] = frozenset(
    {
        "RENDA_FIXA_CDI",
        "TESOURO_DIRETO",
        "IMOVEL",
        "ETF_BRASIL",
        "ETF_INTERNACIONAL",
        "FII",
        "ACOES",
        "CAMBIO",
    }
)

ALLOWED_TIPO_RETORNO: frozenset[str] = frozenset(
    {
        "FIXO_ANUAL",
        "INDEXADO_CDI",
        "INDEXADO_IPCA",
        "INDEXADO_IGPM",
        "IMOVEL_ALUGUEL",
    }
)

REQUIRED_TOP_KEYS: tuple[str, ...] = (
    "janela_anos",
    "moeda_base",
    "cache_validade_horas",
    "monte_carlo",
    "bcb_series",
    "tesouro_titulos",
    "tickers_mercado",
)

REQUIRED_BCB_SERIES: tuple[str, ...] = ("cdi", "selic", "ipca", "igpm", "ptax")


def get_project_root() -> Path:
    """Retorna o diretório raiz do projeto de forma portável (Windows/Linux)."""
    return Path(__file__).resolve().parent.parent


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Valida a estrutura e os valores obrigatórios do config.yaml."""
    if not isinstance(config, dict):
        raise ValueError("config.yaml deve conter um mapeamento YAML válido.")

    missing = [k for k in REQUIRED_TOP_KEYS if k not in config]
    if missing:
        raise ValueError(f"Chaves obrigatórias ausentes em config.yaml: {missing}")

    if not isinstance(config["janela_anos"], int) or config["janela_anos"] <= 0:
        raise ValueError("janela_anos deve ser um inteiro positivo.")

    if not isinstance(config["moeda_base"], str) or not config["moeda_base"].strip():
        raise ValueError("moeda_base deve ser uma string não vazia.")

    if not isinstance(config["cache_validade_horas"], (int, float)) or config["cache_validade_horas"] < 0:
        raise ValueError("cache_validade_horas deve ser numérico >= 0.")

    mc = config["monte_carlo"]
    if not isinstance(mc, dict):
        raise ValueError("monte_carlo deve ser um dicionário.")
    for key in ("n_simulacoes", "horizonte_acumulacao_anos", "seed"):
        if key not in mc or not isinstance(mc[key], int):
            raise ValueError(f"monte_carlo.{key} deve ser um inteiro.")
    if mc["n_simulacoes"] <= 0 or mc["horizonte_acumulacao_anos"] <= 0:
        raise ValueError("monte_carlo.n_simulacoes e horizonte_acumulacao_anos devem ser > 0.")

    bcb = config["bcb_series"]
    if not isinstance(bcb, dict):
        raise ValueError("bcb_series deve ser um dicionário.")
    for key in REQUIRED_BCB_SERIES:
        if key not in bcb or not isinstance(bcb[key], int) or bcb[key] <= 0:
            raise ValueError(f"bcb_series.{key} deve ser um código inteiro positivo.")

    for section, id_field in (("tesouro_titulos", "id_ativo"), ("tickers_mercado", "ticker")):
        items = config[section]
        if not isinstance(items, list) or len(items) == 0:
            raise ValueError(f"{section} deve ser uma lista não vazia.")
        seen_ids: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(f"Cada item em {section} deve ser um dicionário.")
            item_id = item.get(id_field)
            if not isinstance(item_id, str) or not item_id.strip():
                raise ValueError(f"Item em {section} sem '{id_field}' válido.")
            if item_id in seen_ids:
                raise ValueError(f"Identificador duplicado '{item_id}' em {section}.")
            seen_ids.add(item_id)

            classe = item.get("classe")
            if classe not in ALLOWED_CLASSES:
                raise ValueError(
                    f"Classe inválida '{classe}' para '{item_id}' em {section}. "
                    f"Permitidas: {sorted(ALLOWED_CLASSES)}"
                )
            ir = item.get("aliquota_ir")
            if not isinstance(ir, (int, float)) or not (0.0 <= float(ir) <= 1.0):
                raise ValueError(f"aliquota_ir inválida para '{item_id}': {ir}")
            liq = item.get("liquidez_dias")
            if not isinstance(liq, int) or liq < 0:
                raise ValueError(f"liquidez_dias inválida para '{item_id}': {liq}")

            if section == "tesouro_titulos" and not item.get("tipo_titulo"):
                raise ValueError(f"tipo_titulo obrigatório para '{item_id}' em tesouro_titulos.")
            if section == "tickers_mercado" and item.get("moeda") not in ("BRL", "USD"):
                raise ValueError(f"moeda deve ser 'BRL' ou 'USD' para '{item_id}'.")

    return config


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Carrega e valida config.yaml a partir do caminho informado ou da raiz do projeto."""
    path = Path(config_path) if config_path is not None else get_project_root() / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de configuração não encontrado: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return validate_config(raw)
