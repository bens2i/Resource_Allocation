"""Testes unitários para o modelo FIRE e Curva de Gastos por Ciclo de Vida."""

from __future__ import annotations

import pytest

from src.analytics.fire_lifecycle import (
    adicional_filhos,
    build_spending_curve,
    fator_etapa,
    gasto_mensal_real,
    get_fire_lifecycle_config,
    simulate_fire,
)


@pytest.mark.parametrize(
    "idade,esperado",
    [
        (20, 0.75),
        (34, 0.75),
        (35, 1.00),
        (45, 1.00),
        (54, 1.00),
        (55, 0.80),
        (69, 0.80),
        (70, 0.70),
        (79, 0.70),
        (80, 0.85),
        (95, 0.85),
    ],
)
def test_fator_etapa_limites_exatos(idade: int, esperado: float):
    assert fator_etapa(idade) == esperado


def test_adicional_filhos_e_gatilho_ninho_vazio():
    # Sem filhos
    assert adicional_filhos(idade=40, idade_atual=35, qtd_filhos=0, idade_filho_mais_novo=0) == 0.0

    # 1 filho de 5 anos quando usuário tem 35 -> aos 52 (caçula 22) ainda aplica +25%; aos 53 (caçula 23) zera
    assert adicional_filhos(idade=52, idade_atual=35, qtd_filhos=1, idade_filho_mais_novo=5) == 0.25
    assert adicional_filhos(idade=53, idade_atual=35, qtd_filhos=1, idade_filho_mais_novo=5) == 0.00

    # 2 filhos -> +45% antes dos 23, 0% a partir de 23
    assert adicional_filhos(idade=45, idade_atual=35, qtd_filhos=2, idade_filho_mais_novo=10) == 0.45
    assert adicional_filhos(idade=48, idade_atual=35, qtd_filhos=2, idade_filho_mais_novo=10) == 0.00

    # 3 ou mais filhos -> +60% antes dos 23, 0% a partir de 23
    assert adicional_filhos(idade=40, idade_atual=35, qtd_filhos=3, idade_filho_mais_novo=12) == 0.60
    assert adicional_filhos(idade=40, idade_atual=35, qtd_filhos=5, idade_filho_mais_novo=12) == 0.60
    assert adicional_filhos(idade=46, idade_atual=35, qtd_filhos=3, idade_filho_mais_novo=12) == 0.00


def test_gasto_mensal_real_multiplicativo_vs_fixo():
    # Idade 40 (fator 1.00), 2 filhos (caçula 10 -> +0.45), gasto base 10.000 => 14.500
    g_ciclo = gasto_mensal_real(
        gasto_base=10000.0,
        idade=40,
        idade_atual=35,
        qtd_filhos=2,
        idade_filho_mais_novo=5,
        regime="ciclo_vida",
    )
    assert g_ciclo == pytest.approx(14500.0)

    # Idade 72 (Slow-Go 0.70), filhos já independentes (>= 23) => 7.000
    g_slow = gasto_mensal_real(
        gasto_base=10000.0,
        idade=72,
        idade_atual=35,
        qtd_filhos=2,
        idade_filho_mais_novo=5,
        regime="ciclo_vida",
    )
    assert g_slow == pytest.approx(7000.0)

    # Regime fixo ignora etapa e filhos
    g_fixo = gasto_mensal_real(
        gasto_base=10000.0,
        idade=72,
        idade_atual=35,
        qtd_filhos=2,
        idade_filho_mais_novo=5,
        regime="fixo",
    )
    assert g_fixo == pytest.approx(10000.0)


def test_build_spending_curve_and_fire_simulation():
    curve = build_spending_curve(
        idade_atual=35,
        expectativa_vida=95,
        gasto_base=10000.0,
        qtd_filhos=1,
        idade_filho_mais_novo=5,
        regime="ciclo_vida",
    )
    assert len(curve) == 61
    assert curve[0]["idade"] == 35
    assert curve[-1]["idade"] == 95
    assert curve[-1]["fator_etapa"] == 0.85

    sim_ciclo = simulate_fire(
        idade_atual=45,
        idade_fire=55,
        expectativa_vida=95,
        patrimonio_inicial=2_000_000.0,
        gasto_base_mensal=10_000.0,
        mu_mensal_real=0.0045,
        vol_mensal_real=0.025,
        qtd_filhos=1,
        idade_filho_mais_novo=15,
        regime="ciclo_vida",
        n_simulacoes=600,
        seed=42,
    )
    sim_fixo = simulate_fire(
        idade_atual=45,
        idade_fire=55,
        expectativa_vida=95,
        patrimonio_inicial=2_000_000.0,
        gasto_base_mensal=10_000.0,
        mu_mensal_real=0.0045,
        vol_mensal_real=0.025,
        qtd_filhos=1,
        idade_filho_mais_novo=15,
        regime="fixo",
        n_simulacoes=600,
        seed=42,
    )

    assert 0.0 <= sim_ciclo["risco_ruina_pct"] <= 1.0
    assert 0.01 <= sim_ciclo["swr_anual"] <= 0.15
    # Consumo programado do principal sempre gera renda mensal maior que renda perpétua
    assert sim_ciclo["renda_consumo_principal_mensal"] > sim_ciclo["renda_perpetua_mensal"]
    # Após independência dos filhos (idade 53), curva de ciclo de vida gasta menos na aposentadoria (0.80/0.70/0.85)
    assert sim_ciclo["risco_ruina_pct"] <= sim_fixo["risco_ruina_pct"] + 0.02
    assert sim_ciclo["swr_anual"] >= sim_fixo["swr_anual"]

    cfg_fire = get_fire_lifecycle_config()
    assert cfg_fire["idade_ninho_vazio"] == 23
    assert len(cfg_fire["embasamento_empirico"]) == 4
