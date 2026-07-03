# Copa 2026 Analytics ⚽🏆

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Streamlit](https://img.shields.io/badge/streamlit-1.37%2B-FF4B4B)
![License](https://img.shields.io/badge/license-MIT-green)

Dashboard interativo e preditor de resultados para a Copa do Mundo FIFA 2026,
construído em Python. Combina um painel analítico em tempo real (Streamlit +
Plotly) com um modelo de machine learning (XGBoost/Logistic Regression,
selecionado automaticamente pelo melhor log-loss) treinado em partidas
históricas reais da Copa do Mundo para estimar probabilidades de vitória,
empate e derrota em qualquer confronto.

> Projeto de portfólio — código documentado, tipado, e organizado para deploy
> direto no Streamlit Community Cloud.

## Screenshots

`[screenshot: Visão Geral]`

`[screenshot: Análise por Seleção]`

`[screenshot: Preditor de Resultados]`

## Funcionalidades

Interface responsiva (mobile-first), com identidade visual temática da Copa
(verde-gramado + dourado) e bandeiras reais das seleções.

- **Visão Geral** — KPIs do torneio, artilharia, gols por faixa de minuto,
  classificação por grupo e um **chaveamento do mata-mata interativo** (clique
  no vencedor de cada jogo e a chave avança sozinha até o campeão).
- **Calendário** — todos os jogos da Copa em cards com bandeiras, placares e
  próximas partidas, com filtro por seleção e por status (disputados/próximos).
- **Análise por Seleção** — radar de desempenho, linha do tempo de resultados
  e estatísticas de jogadores.
- **Preditor** — escolha duas seleções e veja as chances de forma visual
  (barra de probabilidade + cards de vitória/empate/derrota) e uma comparação
  direta e legível dos fatores que mais pesam (forma, gols marcados/sofridos).

## Fonte dos dados

O projeto foi desenhado para usar os datasets do Kaggle listados abaixo via
`scripts/download_data.py`. Nesta instância de desenvolvimento, sem
credenciais da Kaggle API configuradas, os dados em `data/raw/` foram
obtidos via scraping da Wikipedia (artigos "2026 FIFA World Cup" para o
torneio ao vivo, e os artigos de cada edição de 1938–2022 para o histórico)
como fonte alternativa confiável. Isso significa:

- `data/raw/fifa_world_cup_2026/matches.csv` — todas as partidas reais
  disputadas no torneio até o momento (fase de grupos completa + mata-mata em
  andamento), com placares reais; jogos futuros aparecem com placar em branco,
  que o pipeline de limpeza (`scripts/preprocess.py`) preserva como ausente
  em vez de preencher com uma mediana (o que fabricaria um resultado falso).
- `data/raw/fifa_world_cup_2026/players.csv` — artilheiros reais (nome, seleção,
  gols) da tabela de goleadores da Wikipedia.
- `data/raw/fifa_world_cup_2026/events.csv` — um evento por gol real marcado,
  com minuto. **Não há dados de cartões** — o formato usado pela Wikipedia
  para 2026 não registra cautions/expulsões por partida, então o card
  "Total de cartões" da Visão Geral é substituído por "Partidas disputadas"
  quando não há essa informação, em vez de mostrar um "0" enganoso.
- Não existe `team_stats.csv` real (posse de bola, xG por seleção e fair play
  não têm fonte pública confiável e agregada que encontramos) — por isso o
  scatter de xG na Visão Geral e 3 das 6 dimensões do radar em Análise por
  Seleção mostram um aviso de dado indisponível em vez de números inventados.
  O radar usa apenas as dimensões calculáveis a partir do placar real
  (ataque, defesa, aproveitamento de pontos, saldo de gols).
- `data/raw/fifa_world_cup_history/train.csv` — **928 partidas reais** de 20
  edições da Copa (1938–2022; faltam 1930 e 1934, não raspadas). Diferente do
  dataset Kaggle original, esta fonte **não inclui ranking FIFA nem xG
  histórico** — só data, seleções, placar e fase. Por isso `home_ranking`,
  `away_ranking`, `home_xg_avg` e `away_xg_avg` ficam sem sinal real no
  treino atual (o pipeline preenche com 0 em vez de inventar valores); as
  features de forma e média de gols, por outro lado, são 100% calculadas a
  partir do histórico real via janela móvel. Se você rodar
  `download_data.py` com suas próprias credenciais Kaggle, o dataset
  histórico original traz ranking/forma/valor de mercado prontos e essas
  features passam a ter sinal real também.

## Stack

Python 3.11+ · pandas/numpy · Streamlit · Plotly/Altair · scikit-learn ·
XGBoost · SHAP · Optuna · joblib · Kaggle API

## Estrutura do projeto

```
copa2026/
├── data/
│   ├── raw/          # datasets originais do Kaggle (gitignored)
│   └── processed/    # dados limpos e features engenheiradas
├── models/
│   ├── predictor.joblib      # modelo serializado (gitignored)
│   ├── metrics.json          # métricas de avaliação
│   └── team_features.parquet # tabela de referência por seleção
├── notebooks/
│   └── 01_eda.ipynb
├── scripts/
│   ├── utils.py           # helpers compartilhados (normalização, matching de colunas)
│   ├── download_data.py   # baixa os datasets via Kaggle API
│   ├── preprocess.py      # limpeza e merge das tabelas do dataset ao vivo
│   └── train_model.py     # feature engineering, tuning, treino e serialização
├── app/
│   ├── main.py             # entrada do Streamlit
│   ├── pages/
│   │   ├── overview.py
│   │   ├── team_analysis.py
│   │   └── predictor.py
│   └── components/
│       ├── charts.py       # funções reutilizáveis de gráficos (Plotly)
│       ├── metrics.py       # cards de métricas
│       └── data.py          # loaders cacheados (@st.cache_data / @st.cache_resource)
├── .streamlit/config.toml
└── requirements.txt
```

## Instalação

### 1. Ambiente virtual

```bash
python3.11 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Credenciais da Kaggle API

Crie um token em [kaggle.com/settings](https://www.kaggle.com/settings) →
API → *Create New Token*, depois configure via `.env`:

```bash
cp .env.example .env
# edite .env com KAGGLE_USERNAME e KAGGLE_KEY
```

(Alternativamente, coloque o `kaggle.json` baixado em `~/.kaggle/kaggle.json`.)

### 3. Baixar e preparar os dados

```bash
python scripts/download_data.py   # baixa os dois datasets do Kaggle
python scripts/preprocess.py      # limpa e mescla o dataset ao vivo de 2026
python scripts/train_model.py     # treina, tuna e serializa o preditor
```

`train_model.py` roda 100 trials de Optuna por padrão — use `--trials 20` para
uma iteração mais rápida durante desenvolvimento.

### 4. Manter os dados atualizados (um comando)

Com a Copa em andamento, atualize os dados do torneio (partidas, placares,
artilheiros e eventos de gol) direto da Wikipedia com **um único comando** —
sem precisar de credenciais do Kaggle:

```bash
make update            # raspa os dados novos + roda o preprocess
# ou, equivalente:
python scripts/update_data.py

make update-retrain    # idem, e ainda re-treina o modelo com os dados novos
```

O `scripts/update_data.py` lê o wikitext estruturado dos artigos da Copa 2026
na Wikipedia, reescreve os CSVs em `data/raw/fifa_world_cup_2026/` e regenera
os `.parquet` processados. Partidas ainda não disputadas ficam com placar em
branco (nunca são inventadas) e estatísticas sem fonte confiável são omitidas
em vez de estimadas. Depois é só recarregar o app (ou, no Streamlit Cloud,
dar `git commit`/`push` dos dados atualizados).

## Rodando localmente

```bash
streamlit run app/main.py
```

O app é resiliente a dados ausentes: se algum arquivo de `data/processed/` ou
`models/` ainda não existir (por exemplo, antes do primeiro
`preprocess.py`/`train_model.py`, ou enquanto a Copa 2026 ainda está em
andamento e certas tabelas não foram publicadas), a página correspondente
mostra um aviso amigável em vez de quebrar.

## Deploy no Streamlit Community Cloud

1. Suba o repositório para o GitHub (o `.gitignore` já exclui `data/raw/` e
   `*.joblib`).
2. **Gere os artefatos do modelo antes de commitar**: rode o pipeline
   completo localmente (`download_data.py` → `preprocess.py` →
   `train_model.py`) e então **remova temporariamente `*.joblib` do
   `.gitignore`** (ou use `git add -f`) para commitar `models/predictor.joblib`
   e `models/team_features.parquet` — o Streamlit Cloud não roda o pipeline de
   treino, então esses artefatos precisam estar no repositório. Da mesma
   forma, comite `data/processed/*.parquet` se quiser que o dashboard ao vivo
   funcione sem reprocessar dados no servidor.
3. Acesse [share.streamlit.io](https://share.streamlit.io), conecte sua conta
   do GitHub e selecione o repositório.
4. Configure:
   - **Main file path**: `app/main.py`
   - **Python version**: 3.11
5. Se o app precisar re-baixar dados do Kaggle em tempo de build, adicione
   `KAGGLE_USERNAME` e `KAGGLE_KEY` em *Settings → Secrets* (formato TOML).
6. Deploy. Builds subsequentes disparam automaticamente a cada push na branch
   configurada.

## Como funciona o modelo

O preditor é um classificador de 3 classes (`home_win` / `draw` / `away_win`)
treinado sobre partidas históricas de Copas do Mundo. Veja "Fonte dos dados"
acima para o que está realmente disponível na instância atual vs. o dataset
Kaggle original.

**Features:**

| Feature | Descrição |
|---|---|
| `home_ranking`, `away_ranking` | Posição no ranking FIFA no momento do jogo |
| `home_form`, `away_form` | Média de pontos nos últimos 5 jogos |
| `home_avg_goals_scored`, `away_avg_goals_scored` | Média de gols marcados |
| `home_avg_goals_conceded`, `away_avg_goals_conceded` | Média de gols sofridos |
| `home_xg_avg`, `away_xg_avg` | xG médio (quando disponível na fonte) |
| `ranking_diff` | Diferença de ranking entre os times |
| `is_knockout` | Fase eliminatória (1) ou fase de grupos (0) |

Quando o dataset histórico já traz ranking/forma/xG pré-calculados, esses
valores são usados diretamente; caso contrário, `train_model.py` calcula
forma e médias de gols via janela móvel (últimos 5 jogos) a partir do
histórico de partidas de cada seleção.

**Pipeline de treino** (`scripts/train_model.py`):

1. `LogisticRegression` como baseline.
2. `XGBClassifier` com tuning via **Optuna** (100 trials, minimizando
   log-loss em validação cruzada).
3. Avaliação de ambos com **5-fold cross-validation** (accuracy, log-loss,
   F1-macro) — o modelo com menor log-loss é escolhido.
4. Interpretabilidade via **SHAP** (`TreeExplainer`) — tanto para o resumo de
   importância global salvo em `models/metrics.json`, quanto para a
   explicação individual (gráfico waterfall) de cada previsão na página do
   Preditor.
5. Serialização com `joblib` em `models/predictor.joblib`, junto com uma
   tabela de referência por seleção (`models/team_features.parquet`) usada
   para montar as features de qualquer confronto hipotético escolhido pelo
   usuário.

**Disclaimer:** o modelo é treinado em dados históricos e serve para
exploração e curiosidade — não deve ser usado para apostas.

## Qualidade de código

- Type hints em Python 3.11+ em todas as funções.
- Docstrings no padrão Google em módulos e funções públicas.
- Cache de dados/predições pesadas via `@st.cache_data` e `@st.cache_resource`.
- Carregamento de dados tolerante a falhas, com `st.warning`/`st.error`
  amigáveis em vez de stack traces.
- Nenhuma credencial hardcoded — `KAGGLE_USERNAME`/`KAGGLE_KEY` via `.env`
  (ver `.env.example`).

## Licença

MIT.
