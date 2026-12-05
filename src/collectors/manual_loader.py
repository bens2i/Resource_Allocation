"""Carregamento, validação e geração de séries mensais dos ativos manuais (CSV)."""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import ALLOWED_CLASSES, ALLOWED_TIPO_RETORNO

REQUIRED_COLUMNS: tuple[str, ...] = (
    "id_ativo",
    "nome",
    "classe",
    "tipo_retorno",
    "taxa_anual_ou_spread",
    "yield_aluguel_anual",
    "valorizacao_anual_estimada",
    "vacancia_ou_custos_anual",
    "volatilidade_estimada",
    "liquidez_dias",
    "aliquota_ir",
)

FLOAT_COLUMNS: tuple[str, ...] = (
    "taxa_anual_ou_spread",
    "yield_aluguel_anual",
    "valorizacao_anual_estimada",
    "vacancia_ou_custos_anual",
    "volatilidade_estimada",
    "aliquota_ir",
)


def load_manual_assets(csv_path: Path | str) -> pd.DataFrame:
    """Carrega e valida rigorosamente data/ativos_manuais.csv conforme contrato do GEMINI.md."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de ativos manuais não encontrado: {path}")

    df = pd.read_csv(path, encoding="utf-8")
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Colunas obrigatórias ausentes em {path.name}: {missing_cols}")

    df = df[list(REQUIRED_COLUMNS)].copy()

    if df.empty:
        raise ValueError(f"{path.name} não contém nenhum ativo manual.")

    # Verificação de nulos
    null_counts = df.isna().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Valores nulos não permitidos em {path.name}: {cols_with_nulls}")

    # Validação de strings e unicidade de id_ativo
    for col in ("id_ativo", "nome", "classe", "tipo_retorno"):
        df[col] = df[col].astype(str)
        if (df[col].str.strip() == "").any():
            raise ValueError(f"Coluna '{col}' contém valores vazios em {path.name}.")

    if df["id_ativo"].str.contains(r"\s", regex=True).any():
        bad = df.loc[df["id_ativo"].str.contains(r"\s", regex=True), "id_ativo"].tolist()
        raise ValueError(f"id_ativo não pode conter espaços: {bad}")

    if df["id_ativo"].duplicated().any():
        dups = df.loc[df["id_ativo"].duplicated(), "id_ativo"].tolist()
        raise ValueError(f"id_ativo duplicado em {path.name}: {dups}")

    # Validação de Lista Fechada de classes e tipo_retorno
    invalid_classes = set(df["classe"]) - ALLOWED_CLASSES
    if invalid_classes:
        raise ValueError(
            f"Classe(s) fora da Lista Fechada em {path.name}: {sorted(invalid_classes)}. "
            f"Permitidas: {sorted(ALLOWED_CLASSES)}"
        )

    invalid_tipos = set(df["tipo_retorno"]) - ALLOWED_TIPO_RETORNO
    if invalid_tipos:
        raise ValueError(
            f"tipo_retorno inválido em {path.name}: {sorted(invalid_tipos)}. "
            f"Permitidos: {sorted(ALLOWED_TIPO_RETORNO)}"
        )

    # Validação numérica
    for col in FLOAT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any() or not np.isfinite(df[col].to_numpy(dtype=float)).all():
            raise ValueError(f"Coluna numérica '{col}' contém NaN ou Inf em {path.name}.")

    liq = pd.to_numeric(df["liquidez_dias"], errors="coerce")
    if liq.isna().any() or not np.isfinite(liq.to_numpy(dtype=float)).all():
        raise ValueError(f"Coluna 'liquidez_dias' contém valores inválidos em {path.name}.")
    if (liq < 0).any() or ((liq % 1) != 0).any():
        raise ValueError("liquidez_dias deve ser inteiro >= 0.")
    df["liquidez_dias"] = liq.astype(int)

    if (df["aliquota_ir"] < 0.0).any() or (df["aliquota_ir"] > 1.0).any():
        raise ValueError("aliquota_ir deve estar no intervalo [0.0, 1.0].")
    if (df["volatilidade_estimada"] < 0.0).any():
        raise ValueError("volatilidade_estimada deve ser >= 0.0.")

    return df.reset_index(drop=True)


def _apply_estimated_volatility(
    base_returns: np.ndarray,
    vol_anual_alvo: float,
    id_ativo: str,
    seed: int,
) -> np.ndarray:
    """Adiciona ruído determinístico de média zero para atingir a volatilidade anual estimada."""
    n = len(base_returns)
    if vol_anual_alvo <= 0.0 or n < 3:
        return base_returns.copy()

    target_monthly_std = vol_anual_alvo / np.sqrt(12.0)
    current_std = float(np.std(base_returns, ddof=1))
    if current_std >= target_monthly_std:
        return base_returns.copy()

    asset_seed = (seed + zlib.crc32(id_ativo.encode("utf-8"))) % (2**32)
    rng = np.random.default_rng(asset_seed)
    noise = rng.standard_normal(n)
    noise = noise - np.mean(noise)

    # Ortogonaliza o ruído em relação à série base (se não constante) para controle exato da variância
    centered_base = base_returns - np.mean(base_returns)
    base_norm_sq = float(np.dot(centered_base, centered_base))
    if base_norm_sq > 1e-18:
        noise = noise - (float(np.dot(noise, centered_base)) / base_norm_sq) * centered_base
        noise = noise - np.mean(noise)

    noise_std = float(np.std(noise, ddof=1))
    if noise_std <= 1e-12:
        return base_returns.copy()

    needed_std = float(np.sqrt(max(target_monthly_std**2 - current_std**2, 0.0)))
    scaled_noise = noise * (needed_std / noise_std)
    adjusted = base_returns + scaled_noise
    return np.clip(adjusted, -0.95, None)


def generate_manual_monthly_returns(
    manual_df: pd.DataFrame,
    macro_mensal: pd.DataFrame,
    seed: int = 42,
) -> dict[str, pd.Series]:
    """Gera séries mensais determinísticas de retorno nominal para cada ativo manual."""
    idx = macro_mensal.index
    cdi = macro_mensal["cdi"].to_numpy(dtype=float)
    ipca = macro_mensal["ipca"].to_numpy(dtype=float)
    igpm = macro_mensal["igpm"].to_numpy(dtype=float)
    n = len(idx)

    series_map: dict[str, pd.Series] = {}
    for _, row in manual_df.iterrows():
        id_ativo = str(row["id_ativo"])
        tipo = str(row["tipo_retorno"])
        taxa = float(row["taxa_anual_ou_spread"])
        yield_aluguel = float(row["yield_aluguel_anual"])
        valorizacao = float(row["valorizacao_anual_estimada"])
        vacancia = float(row["vacancia_ou_custos_anual"])
        vol_est = float(row["volatilidade_estimada"])

        if tipo == "FIXO_ANUAL":
            r_m = (1.0 + taxa) ** (1.0 / 12.0) - 1.0
            base = np.full(n, r_m, dtype=float)
        elif tipo == "INDEXADO_CDI":
            base = cdi * taxa
        elif tipo == "INDEXADO_IPCA":
            spread_m = (1.0 + taxa) ** (1.0 / 12.0) - 1.0
            base = (1.0 + ipca) * (1.0 + spread_m) - 1.0
        elif tipo == "INDEXADO_IGPM":
            spread_m = (1.0 + taxa) ** (1.0 / 12.0) - 1.0
            base = (1.0 + igpm) * (1.0 + spread_m) - 1.0
        elif tipo == "IMOVEL_ALUGUEL":
            # Retorno nominal anual composto: aluguel líquido + valorização + eventual spread extra
            r_anual = taxa + yield_aluguel + valorizacao - vacancia
            r_m = (1.0 + r_anual) ** (1.0 / 12.0) - 1.0
            base = np.full(n, r_m, dtype=float)
        else:
            raise ValueError(f"tipo_retorno não suportado: {tipo}")

        final_arr = _apply_estimated_volatility(base, vol_est, id_ativo=id_ativo, seed=seed)
        if not np.isfinite(final_arr).all():
            raise ValueError(f"Série gerada para ativo manual '{id_ativo}' contém NaN/Inf.")
        series_map[id_ativo] = pd.Series(final_arr, index=idx, name=id_ativo, dtype=float)

    return series_map
