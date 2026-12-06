# GEMINI.md — Dashboard Público de Alocação de Capital, Risco e FIRE por Ciclo de Vida

## 1. Objetivo e Escopo do Projeto

### Objetivo
Construir um sistema 100% determinístico e estático (arquitetura JAMstack, custo zero de servidor e privacidade total no navegador do usuário) dividido em 4 etapas:
1. **Coleta e Histórico (10 anos):** Capturar e manter em cache incremental séries históricas de 10 anos de indicadores macroeconômicos (CDI, Selic, IPCA, IGP-M, Dólar PTAX), títulos públicos (Tesouro Direto: NTN-B, NTN-F, LFT com marcação a mercado), ativos de bolsa (Ações, ETFs locais e internacionais, FIIs) e ativos manuais (Imóveis e Renda Fixa privada).
2. **Motor Analítico e Simulações:** Calcular métricas de risco intrínseco e complementar por ativo, métricas de portfólio e otimização (Fronteira Eficiente) em dois regimes (**`Com Imóveis`** vs. **`Sem Imóveis`**), projeção futura via Monte Carlo multivariado (evidenciando risco de retorno negativo nos primeiros anos) e modelo previdenciário FIRE com **Curva de Gastos por Ciclo de Vida**.
3. **Aplicação Web Estática (`docs/`):** Gerar `docs/data.json` e uma interface web interativa (`docs/index.html` + `docs/app.js`) onde qualquer visitante simula sua própria idade, filhos, patrimônio e retiradas diretamente no navegador, sem enviar dados pessoais a nenhum servidor.
4. **Automação e Publicação Web:** Configurar workflow do GitHub Actions (`.github/workflows/update_data.yml`) para atualização diária automática dos dados de mercado e deploy contínuo via GitHub Pages.

### Fora de Escopo
- Uso de APIs de IA/LLM em runtime ou no código (todo o desenvolvimento é executado diretamente pelo agente Antigravity e o sistema roda 100% via matemática determinística).
- Backend dinâmico, banco de dados externo ou envio de dados pessoais do usuário para servidores.
- Integração com corretoras ou cálculo tributário individualizado por DARF (usar alíquotas efetivas configuráveis).

### Critério Objetivo de Sucesso
1. Executar `python src/main.py` sem erros, atualizando `data/cache/`, `output/resumo_metricas.csv` e `docs/data.json`.
2. Abrir `docs/index.html` no navegador com as 4 áreas visuais interativas funcionando (alternância `Com Imóveis` / `Sem Imóveis` e recálculo instantâneo do simulador FIRE no cliente).
3. Passar em 100% dos testes unitários e de validação com `pytest` (0 falhas).
4. Finalizar com `git commit` limpo no repositório local.

---

## 2. Ambiente e Stack Técnica

- **Sistema Operacional:** Windows (PowerShell) para desenvolvimento local; Ubuntu (GitHub Actions) para atualização agendada.
- **Agente Executor:** Antigravity (IDE/CLI) atuando diretamente sobre o repositório.
- **Linguagem:** Python 3.12+ (compatível com Python 3.14).
- **Dependências Python (`requirements.txt`):**
  - `pandas`, `numpy`, `scipy` (séries temporais, álgebra matricial, Decomposição de Cholesky e otimização)
  - `requests` (API SGS do Banco Central e CSVs públicos do Tesouro Transparente)
  - `yfinance` (cotações ajustadas `Adj Close` de Ações, ETFs e FIIs)
  - `pyyaml` (leitura de `config.yaml`)
  - `pytest` (testes automatizados)
- **Frontend Web (`docs/`):** HTML5, CSS3 moderno responsivo, JavaScript ES6+ puro e `Plotly.js` via CDN (sem build step de Node/React).
- **Proibido:**
  - Qualquer SDK ou chamada a APIs de IA/LLM (`google-genai`, `openai`, `anthropic`, `langchain`, etc.).
  - Frameworks pesados (Django, Flask, FastAPI, React, Docker).

---

## 3. Arquitetura de Pastas e Módulos

```text
alocacao_recursos/
├── GEMINI.md
├── .gitignore                        # Ignora __pycache__/, .pytest_cache/, .venv/, data/cache/*.tmp
├── config.yaml                       # Parâmetros globais (janela 10 anos, séries BCB, Tesouro, tickers)
├── requirements.txt
├── .github/
│   └── workflows/
│       └── update_data.yml           # GitHub Actions diário (atualiza docs/data.json e faz commit)
├── data/
│   ├── ativos_manuais.csv            # Imóveis residenciais/comerciais e Renda Fixa privada
│   └── cache/                        # Cache histórico em Parquet/CSV para atualização incremental
├── src/
│   ├── __init__.py
│   ├── main.py                       # Orquestrador completo: coleta -> alinhamento -> cálculos -> exportação
│   ├── config_loader.py              # Carrega e valida config.yaml
│   ├── collectors/
│   │   ├── __init__.py
│   │   ├── bcb_collector.py          # Coleta CDI (12), Selic (11), IPCA (433), IGP-M (189) e Dólar PTAX (1)
│   │   ├── tesouro_collector.py      # Coleta histórico de PU e taxas (NTN-B, NTN-F, LFT) do Tesouro Transparente
│   │   ├── market_collector.py       # Coleta histórico de Ações, ETFs e FIIs via yfinance (Adj Close)
│   │   ├── manual_loader.py          # Carrega e valida data/ativos_manuais.csv
│   │   └── aligner.py                # Sincroniza séries diárias/mensais em grade mensal única (10 anos)
│   ├── analytics/
│   │   ├── __init__.py
│   │   ├── returns.py                # Retorno nominal, líquido de IR, real (Fisher) e conversão cambial USD->BRL
│   │   ├── risk.py                   # Risco intrínseco/complementar (Vol, Downside, DD, Recuperação, VaR/CVaR, Inflação)
│   │   ├── optimizer.py              # Métricas de portfólio e Fronteira Eficiente (Com Imóveis vs. Sem Imóveis)
│   │   ├── monte_carlo.py            # Simulação multivariada (Cholesky) de acumulação e risco de retorno negativo
│   │   └── fire_lifecycle.py         # Modelo base FIRE + parâmetros da Curva de Gastos por Ciclo de Vida
│   └── web/
│       ├── __init__.py
│       └── exporter.py               # Gera docs/data.json e output/resumo_metricas.csv
├── docs/                             # Pasta raiz para publicação direta no GitHub Pages
│   ├── index.html                    # Página web pública com as 4 áreas interativas
│   ├── styles.css                    # Estilização limpa e responsiva
│   ├── app.js                        # Motor client-side: filtros, gráficos Plotly e simulador FIRE interativo
│   └── data.json                     # Payload JSON pré-calculado gerado pelo Python
├── output/
│   └── resumo_metricas.csv           # Relatório tabular consolidado
└── tests/
    ├── test_collectors.py
    ├── test_analytics.py
    ├── test_fire_lifecycle.py
    └── test_validations.py
4. Contratos de Entrada e Saída (Schemas)4.1. config.yamlYAMLjanela_anos: 10
moeda_base: "BRL"
cache_validade_horas: 24
monte_carlo:
  n_simulacoes: 2000
  horizonte_acumulacao_anos: 20
  seed: 42
bcb_series:
  cdi: 12        # Taxa CDI diária (%)
  selic: 11      # Taxa Selic diária (%)
  ipca: 433      # IPCA mensal (%)
  igpm: 189      # IGP-M mensal (%)
  ptax: 1        # Dólar PTAX venda (BRL/USD)
tesouro_titulos:
  - id_ativo: "TESOURO_SELIC"
    tipo_titulo: "Tesouro Selic"
    nome: "Tesouro Selic (LFT)"
    classe: "TESOURO_DIRETO"
    liquidez_dias: 1
    aliquota_ir: 0.15
  - id_ativo: "TESOURO_IPCA_LONGO"
    tipo_titulo: "Tesouro IPCA+"
    nome: "Tesouro IPCA+ (NTN-B Principal)"
    classe: "TESOURO_DIRETO"
    liquidez_dias: 1
    aliquota_ir: 0.15
  - id_ativo: "TESOURO_PREFIXADO"
    tipo_titulo: "Tesouro Prefixado"
    nome: "Tesouro Prefixado (LTN/NTN-F)"
    classe: "TESOURO_DIRETO"
    liquidez_dias: 1
    aliquota_ir: 0.15
tickers_mercado:
  - ticker: "BOVA11.SA"
    nome: "ETF Ibovespa (BOVA11)"
    classe: "ETF_BRASIL"
    moeda: "BRL"
    liquidez_dias: 2
    aliquota_ir: 0.15
  - ticker: "SMAL11.SA"
    nome: "ETF Small Caps (SMAL11)"
    classe: "ETF_BRASIL"
    moeda: "BRL"
    liquidez_dias: 2
    aliquota_ir: 0.15
  - ticker: "IVVB11.SA"
    nome: "ETF S&P 500 BRL (IVVB11)"
    classe: "ETF_INTERNACIONAL"
    moeda: "BRL"
    liquidez_dias: 2
    aliquota_ir: 0.15
  - ticker: "WRLD11.SA"
    nome: "ETF Global (WRLD11)"
    classe: "ETF_INTERNACIONAL"
    moeda: "BRL"
    liquidez_dias: 2
    aliquota_ir: 0.15
  - ticker: "IMAB11.SA"
    nome: "ETF Tesouro IPCA+ (IMAB11)"
    classe: "TESOURO_DIRETO"
    moeda: "BRL"
    liquidez_dias: 2
    aliquota_ir: 0.15
  - ticker: "XFIX11.SA"
    nome: "ETF Fundos Imobiliários (XFIX11)"
    classe: "FII"
    moeda: "BRL"
    liquidez_dias: 2
    aliquota_ir: 0.15
4.2. data/ativos_manuais.csv (UTF-8, separador ,)Colunas obrigatórias:id_ativo (string, único, sem espaços)nome (string)classe (string — ver Lista Fechada na Seção 5)tipo_retorno (string: FIXO_ANUAL, INDEXADO_CDI, INDEXADO_IPCA, INDEXADO_IGPM, IMOVEL_ALUGUEL)taxa_anual_ou_spread (float decimal — ex: 0.06 para 6% a.a. ou 1.00 para 100% do CDI)yield_aluguel_anual (float decimal — ex: 0.055 para imóveis; 0.0 para demais)valorizacao_anual_estimada (float decimal — ex: 0.04 para imóveis; 0.0 para demais)vacancia_ou_custos_anual (float decimal — ex: 0.015 para custos/vacância; 0.0 para demais)volatilidade_estimada (float decimal anual — ex: 0.08 para imóvel sem marcação diária)liquidez_dias (int — ex: 1 para liquidez diária, 180 para imóvel)aliquota_ir (float decimal — ex: 0.15, 0.0 para isentos)4.3. output/resumo_metricas.csv (UTF-8, separador ,)Colunas obrigatórias:id_ativo, nome, classe, meses_historico, retorno_nominal_aa, retorno_liquido_aa, retorno_real_aa, volatilidade_aa, downside_deviation_aa, max_drawdown, tempo_recuperacao_meses, var_95_mensal, cvar_95_mensal, risco_inflacionario_pct, sharpe_ratio, sortino_ratio, liquidez_dias, score_risco_0_1004.4. docs/data.json e Interface Web (docs/index.html)O JSON deve alimentar 4 áreas visuais interativas na página web, todas respondendo ao seletor global Com Imóveis | Sem Imóveis:Área 1 — Panorama Macro e Ativos: Cards com IPCA 12m, IGP-M 12m, Selic, CDI, Dólar PTAX e Juros Reais + tabela comparativa ordenável e gráfico de dispersão (Risco x Retorno Real Líquido).Área 2 — Alocação Ótima de Portfólio: Fronteira Eficiente, pesos sugeridos (Carteira Conservadora/Mínima Variância, Carteira Equilibrada/Máximo Sharpe, Carteira Arrojada), métricas do portfólio (Sharpe, Sortino, Contribuição Marginal de Risco) e Matriz de Correlação.Área 3 — Projeção Futura & Risco de Curto Prazo (Acumulação): Cone de Monte Carlo (percentis P10, P25, P50, P75, P90 em valores reais) e gráfico/tabela de Probabilidade de Retorno Real Negativo por Ano (evidenciando que carteiras com maior risco podem ficar negativas antes de convergirem para o positivo).Área 4 — Simulador FIRE & Ciclo de Vida (Usufruto):Inputs interativos calculados em tempo real no navegador (app.js): Idade atual, Idade alvo FIRE, Expectativa de vida (padrão 95), Patrimônio inicial (R$)**, **Gasto mensal base atual (R$), Quantidade de filhos (0, 1, 2, 3+) e Idade do filho mais novo.Seletor de regime de gasto: Gasto Fixo Tradicional vs. Curva Realista de Ciclo de Vida.Indicadores calculados em tempo real: Risco de Falência / Ruína (%), Taxa Segura de Retirada (SWR), Renda Perpétua vs. Consumo Programado do Principal, gráfico sincronizado de evolução do patrimônio (P10, P50, P90) + curva de gasto mensal real por idade, e seção educativa explicando o embasamento empírico (Modigliani, Gourinchas & Parker, David Blanchett e POF/IBGE).5. Regras de Negócio, Fórmulas e Listas FechadasLista Fechada de Classes (classe)Nenhuma classe fora desta lista é permitida:RENDA_FIXA_CDITESOURO_DIRETOIMOVELETF_BRASILETF_INTERNACIONALFIIACOESCAMBIOFórmulas Obrigatórias (Etapa 2)Conversão Cambial (quando moeda == "USD"):r_mensal_brl = (1 + r_mensal_usd) * (1 + var_mensal_ptax) - 1Retorno Real (Equação de Fisher):retorno_real_aa = ((1 + retorno_liquido_aa) / (1 + ipca_aa)) - 1Risco Intrínseco e Complementar (séries mensais):volatilidade_aa = std(r_mensal) * sqrt(12)downside_deviation_aa = sqrt(mean(minimum(r_mensal - cdi_mensal, 0)^2)) * sqrt(12)max_drawdown = min((indice_acumulado / peak_acumulado) - 1)tempo_recuperacao_meses: maior número de meses consecutivos abaixo do pico histórico anterior.var_95_mensal: percentil 5% da série de retornos mensais.cvar_95_mensal: média dos retornos mensais menores ou iguais ao var_95_mensal.risco_inflacionario_pct: proporção de meses em que r_mensal_liquido < ipca_mensal.sharpe_ratio = (retorno_liquido_aa - cdi_liquido_aa) / volatilidade_aa (0.0 se vol == 0).sortino_ratio = (retorno_liquido_aa - cdi_liquido_aa) / downside_deviation_aa (0.0 se downside == 0).score_risco_0_100: 40% volatilidade normalizada + 25% max drawdown normalizado + 20% CVaR 95% normalizado + 15% penalidade de iliquidez (min(liquidez_dias / 180, 1.0)).Curva de Gastos por Ciclo de Vida (Área 4 — FIRE)Para cada idade simulada idade (de idade_atual até expectativa_vida), o gasto mensal real é gasto_base * fator_etapa(idade) * (1 + adicional_filhos(idade)):Fator por Etapa Etária (fator_etapa):idade < 35 (Construção): 0.7535 <= idade <= 54 (Maturidade produtiva): 1.0055 <= idade <= 69 (Aposentadoria Ativa / Go-Go): 0.8070 <= idade <= 79 (Aposentadoria Tranquila / Slow-Go): 0.70idade >= 80 (Longevidade & Saúde / No-Go): 0.85Adicional por Filhos e Gatilho de Ninho Vazio (adicional_filhos):Se qtd_filhos == 0: 0.00Se qtd_filhos >= 1, calcular idade_cacula_no_ano = idade_filho_mais_novo + (idade - idade_atual):Enquanto idade_cacula_no_ano < 23: aplicar +0.25 (1 filho), +0.45 (2 filhos) ou +0.60 (3 ou mais filhos).Quando idade_cacula_no_ano >= 23 (independência financeira): 0.00 automaticamente.6. Validações Obrigatórias e Tratamento de ErrosAntes de salvar docs/data.json e output/resumo_metricas.csv, o pipeline DEVE validar:Integridade de Schema: data/ativos_manuais.csv sem valores nulos nas colunas obrigatórias e apenas classes da Lista Fechada.Sanidade Matemática: Zero ocorrências de NaN, Inf ou -Inf em séries alinhadas, matriz de covariância/correlação e métricas finais.Pesos de Portfólio: Em toda carteira otimizada, abs(sum(pesos) - 1.0) < 1e-6 e todos os pesos >= 0. No cenário Sem Imóveis, o peso de qualquer ativo com classe == "IMOVEL" deve ser estritamente 0.0.Resiliência de Coleta (BCB, Tesouro Transparente, yfinance):Se qualquer fonte externa falhar ou retornar HTTP != 200, carregar o último cache válido em data/cache/ e registrar WARNING no log.Se não existir cache válido para o ativo/série, interromper com erro explícito. Nunca inventar cotações ou taxas silenciosamente.7. Guardrails e Proibições para o AgenteAgente Executor Único: O próprio Antigravity implementa, testa e valida tudo localmente. Nunca adicionar dependências ou chamadas a APIs de IA/LLM.Compatibilidade Windows e Linux: Usar pathlib.Path em todo manipulação de arquivos (funciona tanto no PowerShell local quanto no runner Ubuntu do GitHub Actions).Execução Incremental: Construir uma etapa por vez e rodar pytest ao final de cada etapa antes de prosseguir.GitHub Actions (.github/workflows/update_data.yml): Configurar agendamento (cron: '0 22 * * 1-5' — após fechamento da B3) e gatilho manual (workflow_dispatch) para rodar python src/main.py e commitar docs/data.json automaticamente quando houver atualização.Git Commit Obrigatório: Ao finalizar todas as etapas, confirmar que pytest passa com 0 falhas e que python src/main.py gera docs/data.json e output/resumo_metricas.csv sem erros; inicializar o Git (se necessário), configurar .gitignore e executar git add + git commit de todo o projeto.

---

## 8. Responsividade Mobile e Analytics Privado (`docs/`)

- **Medidor Privado de Visitas (GoatCounter):**
  - As páginas públicas (`docs/index.html` e `docs/educacional.html`) incluem no `<head>` o script oficial do GoatCounter apontando para `https://bens2i.goatcounter.com/count` (`async src="//gc.zgo.at/count.js"`), sem cookies, sem rastreamento invasivo e sem nenhum elemento visual na interface.
- **Viewport e Layout Mobile-First (`docs/index.html` e `docs/styles.css`):**
  - `<meta name="viewport" content="width=device-width, initial-scale=1.0">` e `overflow-x: hidden` em `html, body` para impedir qualquer rolagem horizontal da página inteira.
  - Em `@media (max-width: 768px)`: cabeçalho e seletor global (`Com Imóveis | Sem Imóveis`) em `100%` de largura com botões de altura mínima `44px`; navegação em abas com rolagem horizontal suave e alvos táteis `>= 44px`; cards macroeconômicos (`.kpi-grid-6`) em 2 colunas (e 1 coluna em `@media (max-width: 380px)`); formulário do Simulador FIRE em 1 coluna com `font-size: 16px` nos `input`/`select` (prevenindo zoom automático no Safari/iOS).
- **Tabelas Responsivas com Coluna Fixa (`docs/styles.css` e `docs/index.html`):**
  - Todas as tabelas de dados e a Matriz de Correlação são envolvidas por `.table-responsive` (`overflow-x: auto; -webkit-overflow-scrolling: touch;`).
  - A primeira coluna (`th:first-child, td:first-child`) utiliza `position: sticky; left: 0; z-index: 2;` com fundo sólido para manter o nome do ativo/horizonte visível durante o deslize horizontal.
- **Gráficos Plotly Adaptados ao Celular (`docs/app.js`):**
  - Função utilitária `getResponsivePlotlyLayout(baseLayout)` que preserva intacto o layout desktop (`> 768px`) e, para `window.innerWidth <= 768`, reposiciona a legenda abaixo do gráfico (`legend: { orientation: "h", y: -0.25, x: 0 }`), reduz margens (`margin: { l: 42, r: 12, t: 40, b: 70 }`) e ajusta fontes (`11px` / `14px`).
  - Todas as chamadas `Plotly.newPlot` usam `getPlotlyConfig()` (`{ responsive: true, displayModeBar: window.innerWidth > 768 }`) e um listener debounced de `window.resize` reajusta os gráficos ao redimensionar ou girar o aparelho.
