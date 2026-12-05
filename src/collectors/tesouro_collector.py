"""Coletor histórico de PU e taxas do Tesouro Direto (Tesouro Transparente)."""

from __future__ import annotations

import io
import logging
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

TESOURO_CSV_URL = (
    "https://www.tesourotransparente.gov.br/ckan/dataset/"
    "df56aa42-484a-4a59-8184-7676580c81e3/resource/"
    "796d2059-14e9-44e3-80c9-2d9e30b405c1/download/PrecoTaxaTesouroDireto.csv"
)
TESOURO_CKAN_PACKAGE_URL = (
    "https://www.tesourotransparente.gov.br/ckan/api/3/action/"
    "package_show?id=taxas-dos-titulos-ofertados-pelo-tesouro-direto"
)


def _is_cache_fresh(cache_path: Path, validade_horas: float) -> bool:
    if not cache_path.exists() or validade_horas <= 0:
        return False
    age_seconds = time.time() - cache_path.stat().st_mtime
    return age_seconds < validade_horas * 3600.0


def _read_cache(cache_path: Path) -> pd.DataFrame:
    df = pd.read_csv(cache_path, parse_dates=["data"])
    required = {"data", "retorno_mensal", "indice_pu", "taxa_media"}
    if df.empty or not required.issubset(df.columns):
        raise ValueError(f"Cache Tesouro inválido: {cache_path}")
    for col in ("retorno_mensal", "indice_pu", "taxa_media"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["data", "retorno_mensal", "indice_pu"]).drop_duplicates(
        subset=["data"], keep="last"
    )
    df = df.sort_values("data").set_index("data")
    if df.empty:
        raise ValueError(f"Cache Tesouro sem linhas válidas: {cache_path}")
    return df[["retorno_mensal", "indice_pu", "taxa_media"]]


def _write_cache_atomic(df: pd.DataFrame, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    out = df[["retorno_mensal", "indice_pu", "taxa_media"]].copy().sort_index()
    out.index.name = "data"
    out.reset_index().to_csv(tmp_path, index=False, date_format="%Y-%m-%d")
    tmp_path.replace(cache_path)


def _discover_tesouro_url(session: requests.Session, timeout: int = 30) -> str | None:
    try:
        resp = session.get(TESOURO_CKAN_PACKAGE_URL, timeout=timeout)
        if resp.status_code != 200:
            return None
        data = resp.json()
        resources = data.get("result", {}).get("resources", [])
        for res in resources:
            url = res.get("url", "")
            if "PrecoTaxaTesouroDireto" in url and url.lower().endswith(".csv"):
                return url
    except Exception:
        return None
    return None


def download_tesouro_raw_csv(
    session: requests.Session | None = None,
    timeout: int = 60,
) -> pd.DataFrame:
    """Baixa o CSV público de Preços e Taxas do Tesouro Transparente."""
    own_session = session is None
    sess = session or requests.Session()
    headers = {"User-Agent": "AlocacaoRecursosDashboard/1.0"}
    try:
        urls_to_try = [TESOURO_CSV_URL]
        last_error: Exception | None = None

        for idx in range(2):
            url = urls_to_try[idx] if idx < len(urls_to_try) else None
            if url is None:
                discovered = _discover_tesouro_url(sess, timeout=30)
                if discovered and discovered not in urls_to_try:
                    url = discovered
                else:
                    break
            try:
                resp = sess.get(url, headers=headers, timeout=timeout)
                if resp.status_code != 200:
                    raise RuntimeError(f"Tesouro Transparente retornou HTTP {resp.status_code} ({url}).")
                raw_df = pd.read_csv(
                    io.BytesIO(resp.content),
                    sep=";",
                    decimal=",",
                    encoding="latin-1",
                )
                if raw_df.empty:
                    raise RuntimeError("CSV do Tesouro Transparente retornou vazio.")
                return raw_df
            except Exception as exc:
                last_error = exc
                logger.warning("Tentativa de download do Tesouro falhou (%s): %s", url, exc)

        raise RuntimeError(f"Não foi possível baixar CSV do Tesouro Transparente: {last_error}")
    finally:
        if own_session:
            sess.close()


def _min_duration_years(id_ativo: str, tipo_titulo: str) -> float:
    upper_id = id_ativo.upper()
    if "LONGO" in upper_id or tipo_titulo == "Tesouro IPCA+":
        return 5.0
    if "PREFIXADO" in upper_id or tipo_titulo == "Tesouro Prefixado":
        return 2.0
    return 1.0


def build_tesouro_monthly_series(
    raw_df: pd.DataFrame,
    tipo_titulo: str,
    id_ativo: str,
    janela_anos: int,
    end_date: date | None = None,
) -> pd.DataFrame:
    """Constrói série mensal contínua de retorno com marcação a mercado (chain-linked).

    Calcula o retorno mensal dentro de cada vencimento individual (PU_t / PU_{t-1} - 1)
    para eliminar saltos artificiais de rolagem, e seleciona a mediana dos títulos ativos
    compatíveis com o perfil de duration do ativo.
    """
    df = raw_df.copy()
    df.columns = [c.strip() for c in df.columns]

    required_cols = {"Tipo Titulo", "Data Vencimento", "Data Base"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Colunas obrigatórias ausentes no CSV do Tesouro: {required_cols - set(df.columns)}")

    df["Tipo Titulo"] = df["Tipo Titulo"].astype(str).str.strip()
    sub = df[df["Tipo Titulo"] == tipo_titulo].copy()
    if sub.empty:
        raise ValueError(f"Nenhum registro encontrado no Tesouro para tipo_titulo='{tipo_titulo}'.")

    sub["data_base"] = pd.to_datetime(sub["Data Base"], dayfirst=True, errors="coerce")
    sub["data_venc"] = pd.to_datetime(sub["Data Vencimento"], dayfirst=True, errors="coerce")

    pu_col = "PU Base Manha" if "PU Base Manha" in sub.columns else "PU Venda Manha"
    taxa_col = "Taxa Venda Manha" if "Taxa Venda Manha" in sub.columns else "Taxa Compra Manha"

    sub["pu"] = pd.to_numeric(sub[pu_col].astype(str).str.replace(",", "."), errors="coerce")
    if taxa_col in sub.columns:
        sub["taxa"] = pd.to_numeric(sub[taxa_col].astype(str).str.replace(",", "."), errors="coerce")
    else:
        sub["taxa"] = np.nan

    sub = sub.dropna(subset=["data_base", "data_venc", "pu"])
    sub = sub[sub["pu"] > 0]

    ref_end = end_date or date.today()
    start_cutoff = pd.Timestamp(date(ref_end.year - janela_anos, ref_end.month, 1) - timedelta(days=95))
    end_cutoff = pd.Timestamp(ref_end)
    sub = sub[(sub["data_base"] >= start_cutoff) & (sub["data_base"] <= end_cutoff)]
    if sub.empty:
        raise ValueError(f"Sem observações do Tesouro na janela solicitada para '{tipo_titulo}'.")

    sub["mes"] = sub["data_base"].dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()
    sub = sub.sort_values(["data_venc", "data_base"])

    # Último PU disponível de cada mês para cada vencimento individual
    monthly_bonds = (
        sub.groupby(["data_venc", "mes"], as_index=False)
        .last()[["data_venc", "mes", "pu", "taxa"]]
        .sort_values(["data_venc", "mes"])
    )

    monthly_bonds["prev_mes"] = monthly_bonds.groupby("data_venc")["mes"].shift(1)
    monthly_bonds["prev_pu"] = monthly_bonds.groupby("data_venc")["pu"].shift(1)

    # Garante que o retorno seja entre meses consecutivos do mesmo vencimento
    month_diff = (
        (monthly_bonds["mes"].dt.year - monthly_bonds["prev_mes"].dt.year) * 12
        + (monthly_bonds["mes"].dt.month - monthly_bonds["prev_mes"].dt.month)
    )
    valid = (month_diff == 1) & (monthly_bonds["prev_pu"] > 0)
    monthly_bonds = monthly_bonds[valid].copy()
    monthly_bonds["retorno_mensal"] = monthly_bonds["pu"] / monthly_bonds["prev_pu"] - 1.0
    monthly_bonds["prazo_anos"] = (monthly_bonds["data_venc"] - monthly_bonds["mes"]).dt.days / 365.25

    if monthly_bonds.empty:
        raise ValueError(f"Não foi possível calcular retornos mensais para '{tipo_titulo}'.")

    min_dur = _min_duration_years(id_ativo, tipo_titulo)
    rows = []
    for mes, grp in monthly_bonds.groupby("mes"):
        eligible = grp[grp["prazo_anos"] >= min_dur]
        if eligible.empty:
            eligible = grp.nlargest(min(2, len(grp)), "prazo_anos")
        ret = float(eligible["retorno_mensal"].median())
        taxa = float(eligible["taxa"].median()) if eligible["taxa"].notna().any() else 0.0
        if np.isfinite(ret):
            rows.append((mes, ret, taxa if np.isfinite(taxa) else 0.0))

    if not rows:
        raise ValueError(f"Série mensal resultante vazia para '{tipo_titulo}'.")

    result = pd.DataFrame(rows, columns=["data", "retorno_mensal", "taxa_media"]).sort_values("data")
    result = result.set_index("data")
    # Mantém janela de até janela_anos * 12 + 2 meses para alinhamento posterior
    max_months = janela_anos * 12 + 6
    if len(result) > max_months:
        result = result.iloc[-max_months:]

    result["indice_pu"] = 100.0 * (1.0 + result["retorno_mensal"]).cumprod()
    return result[["retorno_mensal", "indice_pu", "taxa_media"]]


def collect_all_tesouro(
    config: dict[str, Any],
    cache_dir: Path,
    end_date: date | None = None,
    session: requests.Session | None = None,
) -> dict[str, pd.DataFrame]:
    """Coleta histórico mensal de todos os títulos em config['tesouro_titulos']."""
    titulos = config["tesouro_titulos"]
    janela_anos = int(config["janela_anos"])
    validade = float(config["cache_validade_horas"])
    cache_root = Path(cache_dir)

    cached_map: dict[str, pd.DataFrame] = {}
    all_fresh = True
    for item in titulos:
        id_ativo = item["id_ativo"]
        cpath = cache_root / f"tesouro_{id_ativo}.csv"
        if cpath.exists():
            try:
                cached_map[id_ativo] = _read_cache(cpath)
            except Exception as exc:
                logger.warning("Cache Tesouro corrompido para '%s': %s", id_ativo, exc)
                all_fresh = False
        if id_ativo not in cached_map or not _is_cache_fresh(cpath, validade):
            all_fresh = False

    if all_fresh and len(cached_map) == len(titulos):
        logger.info("Usando cache válido do Tesouro Direto para %d títulos.", len(titulos))
        return cached_map

    try:
        raw_df = download_tesouro_raw_csv(session=session)
        results: dict[str, pd.DataFrame] = {}
        for item in titulos:
            id_ativo = item["id_ativo"]
            tipo_titulo = item["tipo_titulo"]
            series_df = build_tesouro_monthly_series(
                raw_df=raw_df,
                tipo_titulo=tipo_titulo,
                id_ativo=id_ativo,
                janela_anos=janela_anos,
                end_date=end_date,
            )
            if id_ativo in cached_map:
                merged = pd.concat([cached_map[id_ativo], series_df])
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                merged["indice_pu"] = 100.0 * (1.0 + merged["retorno_mensal"]).cumprod()
                series_df = merged
            _write_cache_atomic(series_df, cache_root / f"tesouro_{id_ativo}.csv")
            results[id_ativo] = series_df
            logger.info("Tesouro '%s' atualizado: %d meses.", id_ativo, len(series_df))
        return results
    except Exception as exc:
        if len(cached_map) == len(titulos):
            logger.warning(
                "Falha ao atualizar Tesouro Transparente (%s). Usando último cache válido.",
                exc,
            )
            return cached_map
        missing = [item["id_ativo"] for item in titulos if item["id_ativo"] not in cached_map]
        raise RuntimeError(
            f"Falha ao coletar Tesouro Transparente e não há cache válido para {missing}: {exc}"
        ) from exc
