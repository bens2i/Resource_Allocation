"""Coletor de séries históricas macroeconômicas via API SGS do Banco Central (BCB)."""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)

BCB_SGS_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados"
DAILY_SERIES: frozenset[str] = frozenset({"cdi", "selic", "ptax"})
MONTHLY_SERIES: frozenset[str] = frozenset({"ipca", "igpm"})
MAX_CHUNK_DAYS = 1800  # ~5 anos por requisição para respeitar limite da API SGS


def _is_cache_fresh(cache_path: Path, validade_horas: float) -> bool:
    if not cache_path.exists() or validade_horas <= 0:
        return False
    age_seconds = time.time() - cache_path.stat().st_mtime
    return age_seconds < validade_horas * 3600.0


def _read_cache(cache_path: Path) -> pd.DataFrame:
    df = pd.read_csv(cache_path, parse_dates=["data"])
    if df.empty or "data" not in df.columns or "valor" not in df.columns:
        raise ValueError(f"Cache BCB inválido ou vazio: {cache_path}")
    df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
    df = df.dropna(subset=["data", "valor"]).drop_duplicates(subset=["data"], keep="last")
    df = df.sort_values("data").set_index("data")
    if df.empty:
        raise ValueError(f"Cache BCB sem registros válidos: {cache_path}")
    return df[["valor"]]


def _write_cache_atomic(df: pd.DataFrame, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    out = df[["valor"]].copy().sort_index()
    out.index.name = "data"
    out.reset_index().to_csv(tmp_path, index=False, date_format="%Y-%m-%d")
    tmp_path.replace(cache_path)


def _fetch_sgs_chunk(
    codigo: int,
    start_date: date,
    end_date: date,
    session: requests.Session,
    timeout: int = 30,
) -> pd.DataFrame:
    url = BCB_SGS_URL.format(codigo=codigo)
    params = {
        "formato": "json",
        "dataInicial": start_date.strftime("%d/%m/%Y"),
        "dataFinal": end_date.strftime("%d/%m/%Y"),
    }
    headers = {
        "Accept": "application/json",
        "User-Agent": "AlocacaoRecursosDashboard/1.0",
    }
    resp = session.get(url, params=params, headers=headers, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(
            f"API SGS BCB retornou HTTP {resp.status_code} para série {codigo} "
            f"({start_date} a {end_date})."
        )
    payload = resp.json()
    if not isinstance(payload, list):
        raise RuntimeError(f"Resposta inesperada da API SGS BCB para série {codigo}: {type(payload)}")
    if not payload:
        return pd.DataFrame(columns=["valor"], index=pd.DatetimeIndex([], name="data"))

    records = []
    for row in payload:
        dt_str = row.get("data")
        val_str = row.get("valor")
        if dt_str is None or val_str is None:
            continue
        try:
            val = float(str(val_str).replace(",", "."))
        except ValueError:
            continue
        records.append((dt_str, val))

    if not records:
        return pd.DataFrame(columns=["valor"], index=pd.DatetimeIndex([], name="data"))

    df = pd.DataFrame(records, columns=["data", "valor"])
    df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y", errors="coerce")
    df = df.dropna(subset=["data", "valor"]).drop_duplicates(subset=["data"], keep="last")
    return df.sort_values("data").set_index("data")[["valor"]]


def _fetch_sgs_range(
    codigo: int,
    start_date: date,
    end_date: date,
    session: requests.Session | None = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """Busca uma série SGS em fatias de até 5 anos para respeitar o limite da API do BCB."""
    own_session = session is None
    sess = session or requests.Session()
    chunks: list[pd.DataFrame] = []
    try:
        cur = start_date
        while cur <= end_date:
            chunk_end = min(cur + timedelta(days=MAX_CHUNK_DAYS), end_date)
            chunk_df = _fetch_sgs_chunk(codigo, cur, chunk_end, session=sess, timeout=timeout)
            if not chunk_df.empty:
                chunks.append(chunk_df)
            cur = chunk_end + timedelta(days=1)
    finally:
        if own_session:
            sess.close()

    if not chunks:
        raise RuntimeError(f"Nenhum dado retornado pela API SGS BCB para série {codigo}.")

    merged = pd.concat(chunks)
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return merged


def fetch_bcb_series(
    nome: str,
    codigo: int,
    janela_anos: int,
    cache_dir: Path,
    cache_validade_horas: float = 24.0,
    end_date: date | None = None,
    session: requests.Session | None = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """Coleta série do BCB com cache incremental e fallback resiliente em caso de falha."""
    ref_end = end_date or date.today()
    # Buffer extra de 95 dias para garantir 120 meses completos após pct_change/alinhamento
    req_start = date(ref_end.year - janela_anos, ref_end.month, 1) - timedelta(days=95)
    cache_path = Path(cache_dir) / f"bcb_{nome}.csv"

    cached_df: pd.DataFrame | None = None
    if cache_path.exists():
        try:
            cached_df = _read_cache(cache_path)
        except Exception as exc:
            logger.warning("Cache BCB corrompido para '%s' (%s); ignorando cache antigo.", nome, exc)
            cached_df = None

    covers_window = (
        cached_df is not None
        and not cached_df.empty
        and cached_df.index.min().date() <= req_start + timedelta(days=45)
    )

    if cached_df is not None and covers_window and _is_cache_fresh(cache_path, cache_validade_horas):
        logger.info("Usando cache BCB válido para '%s' (%d registros).", nome, len(cached_df))
        return cached_df

    # Atualização incremental quando cache cobre o início da janela
    fetch_start = req_start
    if cached_df is not None and covers_window:
        last_cached = cached_df.index.max().date()
        fetch_start = max(req_start, last_cached - timedelta(days=45))

    try:
        new_df = _fetch_sgs_range(
            codigo=codigo,
            start_date=fetch_start,
            end_date=ref_end,
            session=session,
            timeout=timeout,
        )
        if cached_df is not None and covers_window:
            combined = pd.concat([cached_df, new_df])
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        else:
            combined = new_df
        _write_cache_atomic(combined, cache_path)
        logger.info("Série BCB '%s' (código %d) atualizada: %d registros.", nome, codigo, len(combined))
        return combined
    except Exception as exc:
        if cached_df is not None and not cached_df.empty:
            logger.warning(
                "Falha ao coletar série BCB '%s' (código %d): %s. "
                "Carregando último cache válido em %s.",
                nome,
                codigo,
                exc,
                cache_path,
            )
            return cached_df
        raise RuntimeError(
            f"Falha ao coletar série BCB '{nome}' (código {codigo}) e não existe cache válido "
            f"em {cache_path}: {exc}"
        ) from exc


def collect_all_bcb(
    config: dict[str, Any],
    cache_dir: Path,
    end_date: date | None = None,
    session: requests.Session | None = None,
) -> dict[str, pd.DataFrame]:
    """Coleta todas as séries configuradas em config['bcb_series']."""
    janela_anos = int(config["janela_anos"])
    validade = float(config["cache_validade_horas"])
    result: dict[str, pd.DataFrame] = {}

    own_session = session is None
    sess = session or requests.Session()
    try:
        for nome, codigo in config["bcb_series"].items():
            result[nome] = fetch_bcb_series(
                nome=nome,
                codigo=int(codigo),
                janela_anos=janela_anos,
                cache_dir=cache_dir,
                cache_validade_horas=validade,
                end_date=end_date,
                session=sess,
            )
    finally:
        if own_session:
            sess.close()

    return result
