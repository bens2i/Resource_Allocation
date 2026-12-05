"""Modelo FIRE e Curva de Gastos por Ciclo de Vida (Área 4)."""

from __future__ import annotations

from typing import Any

import numpy as np

LIFECYCLE_STAGES: tuple[dict[str, Any], ...] = (
    {"nome": "Construção", "idade_min": 0, "idade_max": 34, "fator": 0.75},
    {"nome": "Maturidade Produtiva", "idade_min": 35, "idade_max": 54, "fator": 1.00},
    {"nome": "Aposentadoria Ativa (Go-Go)", "idade_min": 55, "idade_max": 69, "fator": 0.80},
    {"nome": "Aposentadoria Tranquila (Slow-Go)", "idade_min": 70, "idade_max": 79, "fator": 0.70},
    {"nome": "Longevidade & Saúde (No-Go)", "idade_min": 80, "idade_max": 130, "fator": 0.85},
)

CHILDREN_ADDON: dict[int, float] = {
    0: 0.00,
    1: 0.25,
    2: 0.45,
    3: 0.60,  # 3 ou mais filhos
}

EMPTY_NEST_AGE: int = 23


def fator_etapa(idade: int) -> float:
    """Retorna o multiplicador etário conforme regra exata da Seção 5 do GEMINI.md."""
    if idade < 35:
        return 0.75
    if idade <= 54:
        return 1.00
    if idade <= 69:
        return 0.80
    if idade <= 79:
        return 0.70
    return 0.85


def nome_etapa(idade: int) -> str:
    """Retorna o rótulo descritivo da fase do ciclo de vida para uma idade."""
    if idade < 35:
        return "Construção"
    if idade <= 54:
        return "Maturidade Produtiva"
    if idade <= 69:
        return "Aposentadoria Ativa (Go-Go)"
    if idade <= 79:
        return "Aposentadoria Tranquila (Slow-Go)"
    return "Longevidade & Saúde (No-Go)"


def adicional_filhos(
    idade: int,
    idade_atual: int,
    qtd_filhos: int,
    idade_filho_mais_novo: int,
) -> float:
    """Calcula adicional percentual por filhos com gatilho automático de Ninho Vazio aos 23 anos."""
    if qtd_filhos <= 0:
        return 0.00
    idade_cacula_no_ano = idade_filho_mais_novo + (idade - idade_atual)
    if idade_cacula_no_ano >= EMPTY_NEST_AGE:
        return 0.00
    if qtd_filhos == 1:
        return 0.25
    if qtd_filhos == 2:
        return 0.45
    return 0.60


def gasto_mensal_real(
    gasto_base: float,
    idade: int,
    idade_atual: int,
    qtd_filhos: int = 0,
    idade_filho_mais_novo: int = 0,
    regime: str = "ciclo_vida",
) -> float:
    """Calcula gasto mensal real projetado em uma dada idade."""
    if gasto_base < 0.0:
        raise ValueError("gasto_base deve ser >= 0.")
    if regime == "fixo":
        return float(gasto_base)
    if regime != "ciclo_vida":
        raise ValueError(f"Regime de gasto inválido: '{regime}'. Use 'ciclo_vida' ou 'fixo'.")

    f_etapa = fator_etapa(idade)
    add_filhos = adicional_filhos(idade, idade_atual, qtd_filhos, idade_filho_mais_novo)
    return float(gasto_base * f_etapa * (1.0 + add_filhos))


def build_spending_curve(
    idade_atual: int,
    expectativa_vida: int,
    gasto_base: float,
    qtd_filhos: int = 0,
    idade_filho_mais_novo: int = 0,
    regime: str = "ciclo_vida",
) -> list[dict[str, Any]]:
    """Constrói a curva anual de gastos mensais reais de idade_atual até expectativa_vida."""
    if expectativa_vida <= idade_atual:
        raise ValueError("expectativa_vida deve ser maior que idade_atual.")

    curve: list[dict[str, Any]] = []
    for idade in range(idade_atual, expectativa_vida + 1):
        f_etapa = fator_etapa(idade) if regime == "ciclo_vida" else 1.0
        add_f = (
            adicional_filhos(idade, idade_atual, qtd_filhos, idade_filho_mais_novo)
            if regime == "ciclo_vida"
            else 0.0
        )
        gasto = gasto_mensal_real(
            gasto_base=gasto_base,
            idade=idade,
            idade_atual=idade_atual,
            qtd_filhos=qtd_filhos,
            idade_filho_mais_novo=idade_filho_mais_novo,
            regime=regime,
        )
        curve.append(
            {
                "idade": int(idade),
                "etapa": nome_etapa(idade),
                "fator_etapa": float(f_etapa),
                "adicional_filhos": float(add_f),
                "gasto_mensal_real": float(gasto),
            }
        )
    return curve


def _simulate_ruin_probability(
    patrimonio_inicial: float,
    idade_atual: int,
    idade_fire: int,
    expectativa_vida: int,
    gastos_mensais_por_ano: list[float],
    aporte_mensal_acumulacao: float,
    mu_mensal_real: float,
    vol_mensal_real: float,
    z_matrix: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Roda simulação estocástica de patrimônio anual (acumulação + usufruto)."""
    n_sim, total_months = z_matrix.shape
    total_years = expectativa_vida - idade_atual
    wealth = np.full(n_sim, float(patrimonio_inicial), dtype=float)
    ruined = np.zeros(n_sim, dtype=bool)
    yearly_wealth = np.zeros((n_sim, total_years + 1), dtype=float)
    yearly_wealth[:, 0] = wealth

    month_ptr = 0
    for y_idx in range(total_years):
        idade_ano = idade_atual + y_idx
        em_usufruto = idade_ano >= idade_fire
        gasto_m = gastos_mensais_por_ano[y_idx]
        for _ in range(12):
            r_m = np.clip(mu_mensal_real + vol_mensal_real * z_matrix[:, month_ptr], -0.95, None)
            if em_usufruto:
                wealth = wealth * (1.0 + r_m) - gasto_m
                newly_ruined = wealth <= 0.0
                ruined |= newly_ruined
                wealth = np.where(ruined, 0.0, wealth)
            else:
                wealth = np.maximum(0.0, wealth * (1.0 + r_m) + aporte_mensal_acumulacao)
            month_ptr += 1
        yearly_wealth[:, y_idx + 1] = wealth

    return float(np.mean(ruined)), yearly_wealth


def simulate_fire(
    idade_atual: int,
    idade_fire: int,
    expectativa_vida: int,
    patrimonio_inicial: float,
    gasto_base_mensal: float,
    mu_mensal_real: float,
    vol_mensal_real: float,
    qtd_filhos: int = 0,
    idade_filho_mais_novo: int = 0,
    regime: str = "ciclo_vida",
    aporte_mensal: float = 0.0,
    n_simulacoes: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Executa simulação FIRE completa com Risco de Ruína, SWR, Perpétua vs. Principal."""
    if expectativa_vida <= idade_atual:
        raise ValueError("expectativa_vida deve ser maior que idade_atual.")
    if idade_fire < idade_atual or idade_fire >= expectativa_vida:
        raise ValueError("idade_fire deve estar entre idade_atual e expectativa_vida - 1.")
    if patrimonio_inicial < 0.0 or gasto_base_mensal <= 0.0:
        raise ValueError("patrimonio_inicial >= 0 e gasto_base_mensal > 0 são obrigatórios.")

    curve = build_spending_curve(
        idade_atual=idade_atual,
        expectativa_vida=expectativa_vida,
        gasto_base=gasto_base_mensal,
        qtd_filhos=qtd_filhos,
        idade_filho_mais_novo=idade_filho_mais_novo,
        regime=regime,
    )
    gastos_por_ano = [row["gasto_mensal_real"] for row in curve]

    total_years = expectativa_vida - idade_atual
    total_months = total_years * 12
    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal((int(n_simulacoes), total_months))

    risco_ruina, yearly_wealth = _simulate_ruin_probability(
        patrimonio_inicial=patrimonio_inicial,
        idade_atual=idade_atual,
        idade_fire=idade_fire,
        expectativa_vida=expectativa_vida,
        gastos_mensais_por_ano=gastos_por_ano,
        aporte_mensal_acumulacao=aporte_mensal,
        mu_mensal_real=mu_mensal_real,
        vol_mensal_real=vol_mensal_real,
        z_matrix=z,
    )

    p10 = np.percentile(yearly_wealth, 10, axis=0)
    p50 = np.percentile(yearly_wealth, 50, axis=0)
    p90 = np.percentile(yearly_wealth, 90, axis=0)

    # Patrimônio mediano projetado na data de entrada no FIRE
    idx_fire = idade_fire - idade_atual
    patrimonio_no_fire = float(p50[idx_fire])

    # SWR (Taxa Segura de Retirada com risco de ruína <= 5% no horizonte de usufruto)
    anos_usufruto = expectativa_vida - idade_fire
    months_usufruto = anos_usufruto * 12
    z_fire = z[:, idx_fire * 12 : idx_fire * 12 + months_usufruto]
    fator_shape = [
        gastos_por_ano[y] / gasto_base_mensal for y in range(idx_fire, total_years)
    ]

    low, high = 0.005, 0.15
    for _ in range(22):
        mid = 0.5 * (low + high)
        gastos_teste = [(1.0 * mid / 12.0) * f for f in fator_shape]
        ruin_mid, _ = _simulate_ruin_probability(
            patrimonio_inicial=1.0,
            idade_atual=idade_fire,
            idade_fire=idade_fire,
            expectativa_vida=expectativa_vida,
            gastos_mensais_por_ano=gastos_teste,
            aporte_mensal_acumulacao=0.0,
            mu_mensal_real=mu_mensal_real,
            vol_mensal_real=vol_mensal_real,
            z_matrix=z_fire,
        )
        if ruin_mid <= 0.05:
            low = mid
        else:
            high = mid
    swr_anual = float(low)

    # Renda Perpétua (consome apenas o rendimento real esperado) vs. Consumo Programado do Principal
    r_real_m = max(float(mu_mensal_real), 0.0)
    renda_perpetua_mensal = float(patrimonio_no_fire * r_real_m)
    if r_real_m > 1e-9:
        pmt_factor = r_real_m / (1.0 - (1.0 + r_real_m) ** (-months_usufruto))
        renda_consumo_principal_mensal = float(patrimonio_no_fire * pmt_factor)
    else:
        renda_consumo_principal_mensal = float(patrimonio_no_fire / max(months_usufruto, 1))

    return {
        "regime_gasto": regime,
        "risco_ruina_pct": float(risco_ruina),
        "swr_anual": swr_anual,
        "patrimonio_mediano_fire": patrimonio_no_fire,
        "renda_perpetua_mensal": renda_perpetua_mensal,
        "renda_consumo_principal_mensal": renda_consumo_principal_mensal,
        "trajetoria": {
            "idades": [row["idade"] for row in curve],
            "p10": [float(x) for x in p10],
            "p50": [float(x) for x in p50],
            "p90": [float(x) for x in p90],
            "gasto_mensal_real": [row["gasto_mensal_real"] for row in curve],
        },
    }


def get_fire_lifecycle_config() -> dict[str, Any]:
    """Exporta os parâmetros oficiais e referências empíricas do modelo FIRE para o frontend."""
    return {
        "etapas": list(LIFECYCLE_STAGES),
        "adicional_filhos": {str(k): v for k, v in CHILDREN_ADDON.items()},
        "idade_ninho_vazio": EMPTY_NEST_AGE,
        "defaults": {
            "idade_atual": 35,
            "idade_fire": 55,
            "expectativa_vida": 95,
            "patrimonio_inicial": 500000.0,
            "gasto_base_mensal": 10000.0,
            "qtd_filhos": 1,
            "idade_filho_mais_novo": 5,
            "regime_gasto": "ciclo_vida",
        },
        "embasamento_empirico": [
            {
                "autor": "Franco Modigliani (Prêmio Nobel de Economia)",
                "obra": "Hipótese do Ciclo de Vida (Life-Cycle Hypothesis)",
                "resumo": "Indivíduos suavizam o consumo ao longo da vida, acumulando patrimônio na fase produtiva e desacumulando de forma planejada na aposentadoria.",
            },
            {
                "autor": "Pierre-Olivier Gourinchas & Jonathan A. Parker (2002)",
                "obra": "Consumption over the Life Cycle (Econometrica)",
                "resumo": "Demonstra empiricamente o formato de 'corcova' (hump-shaped) do consumo familiar, atingindo o pico entre 40 e 50 anos devido à composição familiar e filhos.",
            },
            {
                "autor": "David Blanchett (Morningstar, 2014)",
                "obra": "Estimating the True Cost of Retirement (Retirement Spending Smile)",
                "resumo": "Documenta o 'Sorriso de Gastos na Aposentadoria': redução real dos gastos nas fases Go-Go e Slow-Go seguida por leve elevação após os 80 anos por despesas médicas.",
            },
            {
                "autor": "IBGE — Pesquisa de Orçamentos Familiares (POF)",
                "obra": "Perfil de Despesas Familiares no Brasil por Faixa Etária",
                "resumo": "Confirma no Brasil o pico de despesas com educação, habitação e dependentes na meia-idade e maior peso de saúde e medicamentos nas faixas acima de 75–80 anos.",
            },
        ],
    }
