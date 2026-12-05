"""Coletor histórico de PU, taxas vigentes e proxy IMA-B do Tesouro Direto (Tesouro Transparente)."""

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

IMAB_PROXY_ID = "IMAB_PROXY"
IMAB_ETF_FEE_AA = 0.0025  # Taxa de administração anual típica do IMAB11 (0,25% a.a.)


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


def _read_snapshot_cache(cache_path: Path) -> list[dict[str, Any]]:
    df = pd.read_csv(cache_path, encoding="utf-8")
    if df.empty:
        return []
    return df.to_dict(orient="records")


def _write_snapshot_cache_atomic(rows: list[dict[str, Any]], cache_path: Path) -> None:
    if not rows:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(tmp_path, index=False, encoding="utf-8")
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


def _duration_bounds(
    id_ativo: str,
    tipo_titulo: str,
    prazo_min_anos: float | None = None,
    prazo_max_anos: float | None = None,
) -> tuple[float, float]:
    if prazo_min_anos is not None or prazo_max_anos is not None:
        return (
            float(prazo_min_anos if prazo_min_anos is not None else 0.5),
            float(prazo_max_anos if prazo_max_anos is not None else 50.0),
        )
    upper_id = id_ativo.upper()
    if "MEDIO" in upper_id:
        return 4.5, 10.5
    if "LONGO" in upper_id or tipo_titulo == "Tesouro IPCA+":
        return 12.0, 40.0
    if "PREFIXADO" in upper_id or tipo_titulo == "Tesouro Prefixado":
        return 1.5, 6.5
    return 1.0, 6.0


def build_tesouro_monthly_series(
    raw_df: pd.DataFrame,
    tipo_titulo: str,
    id_ativo: str,
    janela_anos: int,
    end_date: date | None = None,
    prazo_min_anos: float | None = None,
    prazo_max_anos: float | None = None,
    fee_aa: float = 0.0,
) -> pd.DataFrame:
    """Constrói série mensal contínua de retorno com marcação a mercado (chain-linked).

    Calcula o retorno mensal dentro de cada vencimento individual (PU_t / PU_{t-1} - 1)
    para eliminar saltos artificiais de rolagem, e seleciona a mediana dos títulos ativos
    na faixa de prazo (duration) configurada.
    """
    df = raw_df.copy()
    df.columns = [c.strip() for c in df.columns]

    required_cols = {"Tipo Titulo", "Data Vencimento", "Data Base"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Colunas obrigatórias ausentes no CSV do Tesouro: {required_cols - set(df.columns)}")

    df["Tipo Titulo"] = df["Tipo Titulo"].astype(str).str.strip()
    if isinstance(tipo_titulo, (list, tuple, set)):
        sub = df[df["Tipo Titulo"].isin(tipo_titulo)].copy()
    else:
        sub = df[df["Tipo Titulo"] == tipo_titulo].copy()
    if sub.empty:
        raise ValueError(f"Nenhum registro encontrado no Tesouro para tipo_titulo='{tipo_titulo}'.")

    sub["data_base"] = pd.to_datetime(sub["Data Base"], dayfirst=True, errors="coerce")
    sub["data_venc"] = pd.to_datetime(sub["Data Vencimento"], dayfirst=True, errors="coerce")

    pu_col = "PU Base Manha" if "PU Base Manha" in sub.columns else "PU Venda Manha"
    taxa_col = "Taxa Compra Manha" if "Taxa Compra Manha" in sub.columns else "Taxa Venda Manha"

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
    sub = sub.sort_values(["Tipo Titulo", "data_venc", "data_base"])

    # Último PU disponível de cada mês para cada vencimento individual
    monthly_bonds = (
        sub.groupby(["Tipo Titulo", "data_venc", "mes"], as_index=False)
        .last()[["Tipo Titulo", "data_venc", "mes", "pu", "taxa"]]
        .sort_values(["Tipo Titulo", "data_venc", "mes"])
    )

    monthly_bonds["prev_mes"] = monthly_bonds.groupby(["Tipo Titulo", "data_venc"])["mes"].shift(1)
    monthly_bonds["prev_pu"] = monthly_bonds.groupby(["Tipo Titulo", "data_venc"])["pu"].shift(1)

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

    min_dur, max_dur = _duration_bounds(
        id_ativo=id_ativo,
        tipo_titulo=tipo_titulo if isinstance(tipo_titulo, str) else "Tesouro IPCA+",
        prazo_min_anos=prazo_min_anos,
        prazo_max_anos=prazo_max_anos,
    )
    monthly_fee = (1.0 + fee_aa) ** (1.0 / 12.0) - 1.0 if fee_aa > 0.0 else 0.0
    mid_dur = 0.5 * (min_dur + min(max_dur, 25.0))

    rows = []
    for mes, grp in monthly_bonds.groupby("mes"):
        eligible = grp[(grp["prazo_anos"] >= min_dur) & (grp["prazo_anos"] <= max_dur)]
        if eligible.empty:
            # Fallback: títulos mais próximos do prazo alvo naquele mês
            grp_sorted = grp.assign(dist=(grp["prazo_anos"] - mid_dur).abs()).sort_values("dist")
            eligible = grp_sorted.head(min(2, len(grp_sorted)))
        ret = float(eligible["retorno_mensal"].median()) - monthly_fee
        taxa = float(eligible["taxa"].median()) if eligible["taxa"].notna().any() else 0.0
        if np.isfinite(ret):
            rows.append((mes, ret, taxa if np.isfinite(taxa) else 0.0))

    if not rows:
        raise ValueError(f"Série mensal resultante vazia para '{tipo_titulo}'.")

    result = pd.DataFrame(rows, columns=["data", "retorno_mensal", "taxa_media"]).sort_values("data")
    result = result.set_index("data")
    max_months = janela_anos * 12 + 6
    if len(result) > max_months:
        result = result.iloc[-max_months:]

    result["indice_pu"] = 100.0 * (1.0 + result["retorno_mensal"]).cumprod()
    return result[["retorno_mensal", "indice_pu", "taxa_media"]]


def extract_current_tesouro_snapshot(raw_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Extrai as taxas e PUs reais mais recentes dos principais títulos do Tesouro Direto."""
    df = raw_df.copy()
    df.columns = [c.strip() for c in df.columns]
    if not {"Tipo Titulo", "Data Vencimento", "Data Base"}.issubset(df.columns):
        return []

    df["Tipo Titulo"] = df["Tipo Titulo"].astype(str).str.strip()
    allowed_types = ("Tesouro Selic", "Tesouro IPCA+", "Tesouro Prefixado")
    sub = df[df["Tipo Titulo"].isin(allowed_types)].copy()
    if sub.empty:
        return []

    sub["dt"] = pd.to_datetime(sub["Data Base"], dayfirst=True, errors="coerce")
    sub["venc"] = pd.to_datetime(sub["Data Vencimento"], dayfirst=True, errors="coerce")
    sub = sub.dropna(subset=["dt", "venc"])
    if sub.empty:
        return []

    last_dt = sub["dt"].max()
    cur = sub[sub["dt"] == last_dt].copy()

    def _to_float(series: pd.Series) -> pd.Series:
        return pd.to_numeric(series.astype(str).str.replace(",", "."), errors="coerce")

    cur["taxa_compra"] = _to_float(cur["Taxa Compra Manha"]) if "Taxa Compra Manha" in cur.columns else np.nan
    cur["taxa_venda"] = _to_float(cur["Taxa Venda Manha"]) if "Taxa Venda Manha" in cur.columns else np.nan
    cur["pu_base"] = _to_float(cur["PU Base Manha"]) if "PU Base Manha" in cur.columns else np.nan
    cur = cur.dropna(subset=["taxa_compra", "pu_base"])
    cur = cur.sort_values(["Tipo Titulo", "venc"])

    snapshot: list[dict[str, Any]] = []
    for _, row in cur.iterrows():
        tipo = str(row["Tipo Titulo"])
        venc_dt = row["venc"]
        prazo_anos = max(0.0, float((venc_dt - last_dt).days / 365.25))
        if tipo == "Tesouro Selic":
            taxa_fmt = f"Selic + {row['taxa_compra']:.2f}% a.a."
        elif tipo == "Tesouro IPCA+":
            taxa_fmt = f"IPCA + {row['taxa_compra']:.2f}% a.a."
        else:
            taxa_fmt = f"{row['taxa_compra']:.2f}% a.a."
        snapshot.append(
            {
                "titulo": f"{tipo} {venc_dt.year}",
                "tipo_titulo": tipo,
                "vencimento": str(venc_dt.date()),
                "ano_vencimento": int(venc_dt.year),
                "prazo_anos": round(prazo_anos, 1),
                "data_ref": str(last_dt.date()),
                "taxa_compra": float(row["taxa_compra"]),
                "taxa_venda": float(row["taxa_venda"]) if np.isfinite(row["taxa_venda"]) else float(row["taxa_compra"]),
                "taxa_formatada": taxa_fmt,
                "pu_base": float(row["pu_base"]),
            }
        )
    return snapshot


def collect_all_tesouro(
    config: dict[str, Any],
    cache_dir: Path,
    end_date: date | None = None,
    session: requests.Session | None = None,
    return_extras: bool = False,
) -> dict[str, pd.DataFrame] | tuple[dict[str, pd.DataFrame], pd.DataFrame | None, list[dict[str, Any]]]:
    """Coleta histórico mensal de todos os títulos em config['tesouro_titulos'].

    Quando return_extras=True, retorna também (imab_proxy_df, snapshot_taxas_hoje).
    """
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

    proxy_path = cache_root / f"tesouro_{IMAB_PROXY_ID}.csv"
    snap_path = cache_root / "tesouro_taxas_hoje.csv"
    cached_proxy: pd.DataFrame | None = None
    cached_snap: list[dict[str, Any]] = []

    if proxy_path.exists():
        try:
            cached_proxy = _read_cache(proxy_path)
        except Exception:
            cached_proxy = None
    if snap_path.exists():
        try:
            cached_snap = _read_snapshot_cache(snap_path)
        except Exception:
            cached_snap = []

    if return_extras and (
        cached_proxy is None
        or not _is_cache_fresh(proxy_path, validade)
        or not cached_snap
        or not _is_cache_fresh(snap_path, validade)
    ):
        all_fresh = False

    if all_fresh and len(cached_map) == len(titulos):
        logger.info("Usando cache válido do Tesouro Direto para %d títulos.", len(titulos))
        if return_extras:
            return cached_map, cached_proxy, cached_snap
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
                prazo_min_anos=item.get("prazo_min_anos"),
                prazo_max_anos=item.get("prazo_max_anos"),
            )
            if id_ativo in cached_map:
                merged = pd.concat([cached_map[id_ativo], series_df])
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                merged["indice_pu"] = 100.0 * (1.0 + merged["retorno_mensal"]).cumprod()
                series_df = merged
            _write_cache_atomic(series_df, cache_root / f"tesouro_{id_ativo}.csv")
            results[id_ativo] = series_df
            logger.info("Tesouro '%s' atualizado: %d meses.", id_ativo, len(series_df))

        # Proxy IMA-B teórico (cesta de NTN-Bs reais com prazo 1 a 15 anos, taxa adm 0,25% a.a.)
        imab_proxy_df: pd.DataFrame | None = None
        try:
            imab_proxy_df = build_tesouro_monthly_series(
                raw_df=raw_df,
                tipo_titulo="Tesouro IPCA+",
                id_ativo=IMAB_PROXY_ID,
                janela_anos=janela_anos,
                end_date=end_date,
                prazo_min_anos=1.0,
                prazo_max_anos=15.0,
                fee_aa=IMAB_ETF_FEE_AA,
            )
            _write_cache_atomic(imab_proxy_df, proxy_path)
            logger.info("Proxy IMA-B teórico (NTN-Bs reais) atualizado: %d meses.", len(imab_proxy_df))
        except Exception as exc:
            logger.warning("Não foi possível gerar proxy IMA-B teórico: %s", exc)
            imab_proxy_df = cached_proxy

        snapshot = extract_current_tesouro_snapshot(raw_df)
        if snapshot:
            _write_snapshot_cache_atomic(snapshot, snap_path)
        else:
            snapshot = cached_snap

        if return_extras:
            return results, imab_proxy_df, snapshot
        return results
    except Exception as exc:
        if len(cached_map) == len(titulos):
            logger.warning(
                "Falha ao atualizar Tesouro Transparente (%s). Usando último cache válido.",
                exc,
            )
            if return_extras:
                return cached_map, cached_proxy, cached_snap
            return cached_map
        missing = [item["id_ativo"] for item in titulos if item["id_ativo"] not in cached_map]
        raise RuntimeError(
            f"Falha ao coletar Tesouro Transparente e não há cache válido para {missing}: {exc}"
        ) from exc
