# ✈️ PLANECRASH ANALYTICS

### Sistema Inteligente de Classificação da Gravidade de Acidentes Aeronáuticos

**Projeto acadêmico de Ciência de Dados, Machine Learning e Large Language Models (LLM).**

Desenvolvido para atender aos requisitos dos Entregáveis 1 e 2.

---

## Integrantes da Equipe

- **Guilherme Vinicius Mello de Lima** — Prontuário: `CG3028461`
- **Luiz Gustavo Alves dos Santos** — Prontuário: `CG302900X`

---

## 1. Visão Geral

O **PLANECRASH ANALYTICS** é uma plataforma acadêmica desenvolvida para analisar registros históricos mundiais de acidentes aeronáuticos e classificar a gravidade das ocorrências em duas classes:

- **Classe 0:** acidente sem vítimas fatais (`total_fatalities = 0`).
- **Classe 1:** acidente com vítimas fatais (`total_fatalities > 0`).

O sistema utiliza características operacionais e informações disponíveis sobre os acidentes para treinar e avaliar três algoritmos supervisionados de Machine Learning.

A aplicação disponibiliza análise exploratória, treinamento, comparação de modelos, simulação de previsões e interpretação dos resultados.

---

## 2. Prevenção de Data Leakage

Para evitar vazamento de informações durante o treinamento, atributos que revelam diretamente o resultado do acidente são excluídos das variáveis preditoras.

Entre os atributos bloqueados estão:

- `total_fatalities`, utilizado somente para construir a variável-alvo;
- `crew_fatalities`;
- `passengers_fatalities`;
- `other_fatalities`;
- `survivors`;
- `circumstances`;
- `crash_cause`.

O pré-processamento é ajustado exclusivamente com os dados de treinamento, evitando que informações do conjunto de teste influenciem o aprendizado do modelo.

A divisão dos dados utiliza proporção de 80% para treinamento e 20% para teste.

---

## 3. Modelos de Machine Learning

Foram implementados três algoritmos supervisionados:

1. **Regressão Logística:** utilizada como modelo de referência (baseline).
2. **Árvore de Decisão:** permite analisar regras e relações entre as variáveis.
3. **Random Forest:** utiliza um conjunto de árvores de decisão para melhorar a capacidade de classificação.

### Resultados da avaliação

A avaliação foi realizada sobre 5.515 registros do conjunto de teste.

| Modelo | Acurácia | Precisão | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Regressão Logística | 70,08% | 77,29% | 68,04% | 72,37% | 78,88% |
| Árvore de Decisão | 71,71% | 77,35% | 71,95% | 74,55% | 80,92% |
| Random Forest | **72,51%** | 76,71% | **75,06%** | **75,88%** | **81,41%** |

### Modelo selecionado: Random Forest

O Random Forest apresentou o melhor score composto, de **76,51%**, e obteve os melhores resultados em acurácia, recall, F1-Score e ROC-AUC.

Embora a Árvore de Decisão tenha apresentado precisão ligeiramente superior, o Random Forest demonstrou o melhor equilíbrio geral entre as métricas consideradas na avaliação.

Na análise de acidentes fatais, o recall é especialmente relevante, pois permite avaliar a capacidade do modelo de identificar ocorrências pertencentes à classe fatal.

---

## 4. Estrutura do Projeto

```text
planecrash-analytics/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
├── .streamlit/
│   └── config.toml
├── data/
├── models/
│   ├── preprocessor.joblib
│   ├── regressao_logistica.joblib
│   ├── arvore_de_decisao.joblib
│   ├── random_forest.joblib
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluation.py
│   ├── prediction.py
│   ├── visualizations.py
│   ├── llm_service.py
│   └── ui_components.py
├── pages/
│   ├── 1_Dataset.py
│   ├── 2_Analise_Exploratoria.py
│   ├── 3_Treinamento.py
│   ├── 4_Comparacao_Modelos.py
│   ├── 5_Predicao.py
│   ├── 6_Analise_IA.py
│   └── 7_Sobre_o_Projeto.py
├── tests/
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   └── test_models.py
└── docs/
    ├── metodologia.md
    └── artigo_cientifico_base.md
```

---

## 5. Tecnologias Utilizadas

- **Python:** linguagem principal.
- **Pandas e NumPy:** manipulação e análise de dados.
- **Scikit-learn:** pré-processamento, treinamento e avaliação dos modelos.
- **Plotly:** visualizações interativas.
- **Streamlit:** desenvolvimento da aplicação web.
- **Joblib:** persistência dos modelos treinados.
- **LLM:** integração opcional com provedores compatíveis com a API da OpenAI.

---

## 6. Instalação e Execução

### Pré-requisitos

- Python 3.11 ou superior.
- Git, caso o projeto seja clonado de um repositório.
- Conexão com a internet para obtenção inicial dos dados, caso necessário.

### 6.1. Obter o projeto

```bash
git clone <URL_DO_REPOSITORIO>
cd planecrash-analytics
```

### 6.2. Criar o ambiente virtual

No Windows:

```cmd
python -m venv .venv
.venv\Scripts\activate
```

### 6.3. Instalar as dependências

```cmd
python -m pip install -r requirements.txt
```

### 6.4. Executar a aplicação

```cmd
python -m streamlit run app.py
```

Após a inicialização, acesse:

`http://localhost:8501`

---

## 7. Configuração da Análise com IA

A aplicação possui um mecanismo de síntese local que permite apresentar interpretações dos resultados mesmo sem uma chave de API configurada.

Para habilitar a integração com um provedor compatível com a API da OpenAI, configure as variáveis de ambiente utilizando o arquivo `.env.example` como referência.

No Windows CMD:

```cmd
copy .env.example .env
```

Edite o arquivo `.env` e informe as configurações correspondentes:

```env
OPENAI_API_KEY=sua_chave_de_api
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
```

A integração externa depende de uma chave válida e de um provedor acessível. Sem essa configuração, a aplicação utiliza o modo de síntese local.

---

## 8. Funcionalidades da Aplicação

A plataforma está organizada nas seguintes áreas:

1. **Dataset:** visualização da base de dados, dicionário de variáveis e informações de integridade.
2. **Análise Exploratória:** gráficos e exploração das características dos registros.
3. **Treinamento:** treinamento dos algoritmos de Machine Learning.
4. **Comparação dos Modelos:** comparação de métricas, matrizes de confusão e curvas ROC.
5. **Predição:** simulação de cenários e classificação de ocorrências.
6. **Análise IA:** interpretação dos resultados, importância das variáveis, comparação dos algoritmos e geração de conteúdo analítico.
7. **Sobre o Projeto:** informações sobre a equipe, metodologia e objetivos acadêmicos.

---

## 9. Testes Automatizados

O projeto possui testes automatizados para verificar componentes de carregamento de dados, pré-processamento e modelos.

Para executar:

```cmd
python -m pytest tests -v
```

---

## 10. Fonte dos Dados

- **Dataset:** PlaneCrashData Dataset.
- **Autor/hospedagem:** Mauro Pello, via Hugging Face Hub.
- **Fonte oficial:** https://huggingface.co/datasets/MauroPello/planecrashdata

---

## 11. Limitações e Considerações Éticas

O PLANECRASH ANALYTICS é uma ferramenta acadêmica de análise histórica de dados, desenvolvida para fins de estudo e pesquisa.

Os resultados representam padrões identificados nos dados utilizados durante o treinamento e não garantem previsões corretas para ocorrências futuras.

O sistema não constitui uma ferramenta certificada de segurança de voo, não substitui laudos periciais de órgãos de investigação aeronáutica e não deve ser utilizado para navegação aérea ou tomada de decisões operacionais reais.

---

**PLANECRASH ANALYTICS — Projeto acadêmico de Ciência de Dados e Machine Learning.**