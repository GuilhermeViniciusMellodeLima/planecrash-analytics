# ✈️ PLANECRASH ANALYTICS

### Classificação Retrospectiva da Gravidade de Acidentes Aeronáuticos utilizando Machine Learning e Inteligência Artificial

**Projeto acadêmico de Ciência de Dados, Machine Learning e Large Language Models (LLM).**

Desenvolvido como projeto acadêmico do curso de Análise e Desenvolvimento de Sistemas do Instituto Federal de São Paulo (IFSP) – Câmpus Caraguatatuba.

---

## 1. Visão Geral

O **PLANECRASH ANALYTICS** é uma aplicação desenvolvida para analisar registros históricos mundiais de acidentes aeronáuticos e classificar as ocorrências em duas categorias:

- **Classe 0:** acidente sem vítimas fatais (`total_fatalities = 0`).
- **Classe 1:** acidente com vítimas fatais (`total_fatalities > 0`).

O sistema utiliza algoritmos supervisionados de Machine Learning para identificar padrões nos dados históricos, avaliar o desempenho dos modelos e realizar classificações com base nas características informadas.

A plataforma também incorpora uma integração opcional com modelos de linguagem (LLMs), permitindo interpretar resultados, comparar algoritmos e auxiliar na elaboração de análises acadêmicas.

O projeto possui finalidade educacional e experimental, não sendo destinado à utilização operacional na aviação.

## 2. Metodologia e Prevenção de Data Leakage

O desenvolvimento contempla etapas de carregamento, limpeza, transformação, treinamento e avaliação dos dados.

Para evitar vazamento de informações (*Data Leakage*), atributos que revelam diretamente o resultado do acidente são excluídos das variáveis preditoras.

Entre os atributos não utilizados no treinamento estão:

- `total_fatalities`, utilizado exclusivamente para construir a variável-alvo;
- `crew_fatalities`;
- `passengers_fatalities`;
- `other_fatalities`;
- `survivors`;
- `circumstances`;
- `crash_cause`.

O pré-processamento é ajustado exclusivamente com os dados de treinamento e posteriormente aplicado ao conjunto de teste.

A divisão dos dados utiliza:

- 80% para treinamento;
- 20% para teste;
- `random_state=42`;
- Estratificação das classes.

O conjunto final utilizado na modelagem contém 27.572 registros válidos.

As variáveis numéricas recebem imputação pela mediana e padronização. As variáveis categóricas recebem imputação e codificação por One-Hot Encoding.

## 3. Modelos de Machine Learning

Foram implementados três algoritmos supervisionados:

1. **Regressão Logística:** modelo de referência (*baseline*) para classificação.
2. **Árvore de Decisão:** algoritmo baseado em regras e divisões das características.
3. **Random Forest:** conjunto de árvores de decisão utilizado para melhorar a capacidade de classificação.

### Resultados da avaliação

A avaliação foi realizada sobre 5.515 registros do conjunto de teste.

| Modelo | Acurácia | Precisão | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Regressão Logística | 70,08% | 77,29% | 68,04% | 72,37% | 78,88% |
| Árvore de Decisão | 71,71% | 77,35% | 71,95% | 74,55% | 80,92% |
| Random Forest | **72,51%** | 76,71% | **75,06%** | **75,88%** | **81,41%** |

### Modelo selecionado: Random Forest

O Random Forest apresentou o melhor score composto, de **76,51%**, além dos melhores resultados em acurácia, recall, F1-Score e ROC-AUC.

A Árvore de Decisão apresentou precisão ligeiramente superior, de 77,35%, enquanto o Random Forest alcançou 76,71%.

O score composto considera os seguintes pesos:

- Recall: 40%;
- F1-Score: 30%;
- ROC-AUC: 15%;
- Precisão: 15%.

O recall recebe maior peso por representar a capacidade de identificar corretamente os acidentes pertencentes à classe com vítimas fatais.

## 4. Estrutura do Projeto

```text
planecrash-analytics/
├── app.py
├── requirements.txt
├── README.md
├── artigo_resultados_ia.md
├── .gitignore
├── .env.example
├── .streamlit/
│   └── config.toml
├── data/
│   └── planecrash_raw.csv
├── models/
│   ├── arvore_de_decisao.joblib
│   ├── metrics.json
│   ├── preprocessor.joblib
│   ├── random_forest.joblib
│   └── regressao_logistica.joblib
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── llm_service.py
│   ├── prediction.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── ui_components.py
│   └── visualizations.py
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
│   ├── test_models.py
│   └── test_preprocessing.py
└── docs/
    ├── artigo_cientifico_base.md
    └── metodologia.md
```

## 5. Tecnologias Utilizadas

- **Python:** linguagem principal.
- **Pandas e NumPy:** manipulação e análise de dados.
- **Scikit-learn:** pré-processamento, treinamento e avaliação dos modelos.
- **Plotly:** visualizações interativas.
- **Streamlit:** desenvolvimento da interface web.
- **Joblib:** persistência dos modelos treinados.
- **Hugging Face Datasets:** obtenção do conjunto de dados.
- **Python-dotenv:** gerenciamento de variáveis de ambiente.
- **OpenAI Python SDK:** integração com provedores compatíveis com a API da OpenAI.
- **Pytest:** execução dos testes automatizados.

## 6. Instalação e Execução

### 6.1. Pré-requisitos

Antes de iniciar, verifique se o ambiente possui:

- Python 3.11 ou superior;
- Git, caso opte por clonar o repositório;
- Conexão com a internet para clonar o projeto e realizar a instalação das dependências.

O projeto foi executado e validado utilizando **Python 3.13.17**.

### 6.2. Obter o projeto

Clone o repositório oficial:

```cmd
git clone https://github.com/GuilhermeViniciusMellodeLima/planecrash-analytics.git
```

Entre na pasta:

```cmd
cd planecrash-analytics
```

### 6.3. Criar o ambiente virtual

No Windows, execute:

```cmd
python -m venv .venv
```

Ative o ambiente virtual:

```cmd
.venv\Scripts\activate
```

Após a ativação, o terminal deverá apresentar `(.venv)` no início da linha.

### 6.4. Instalar as dependências

Atualize o instalador de pacotes:

```cmd
python -m pip install --upgrade pip
```

Instale as bibliotecas necessárias:

```cmd
python -m pip install -r requirements.txt
```

Verifique possíveis conflitos:

```cmd
python -m pip check
```

### 6.5. Executar a aplicação

Com o ambiente virtual ativado, execute:

```cmd
python -m streamlit run app.py
```

Após a inicialização, acesse pelo navegador:

**http://localhost:8501**

Para encerrar a aplicação, pressione `Ctrl + C` no terminal.

## 7. Dados e Modelos Treinados

O repositório já disponibiliza:

- Dataset original em `data/planecrash_raw.csv`;
- Modelos treinados em `models/`;
- Pré-processador em `models/preprocessor.joblib`;
- Métricas de avaliação em `models/metrics.json`.

Dessa forma, não é necessário executar novamente o treinamento para iniciar a aplicação utilizando os artefatos disponibilizados.

### Carregamento dos dados

O carregador de dados utiliza inicialmente o conjunto disponível no Hugging Face Hub, conforme a configuração automática da aplicação.

Caso o acesso remoto falhe, o sistema tenta utilizar o arquivo CSV local como alternativa.

O arquivo local também permite o carregamento dos dados sem depender de uma conexão com o Hugging Face, desde que esteja disponível no caminho esperado.

**Fonte do conjunto de dados:** [PlaneCrashData – Hugging Face](https://huggingface.co/datasets/MauroPello/planecrashdata).

## 8. Configuração da Análise com Inteligência Artificial

A aplicação disponibiliza uma funcionalidade de análise assistida por LLM.

Essa integração é opcional. O sistema possui um mecanismo de síntese local que permite apresentar interpretações dos resultados mesmo sem uma chave de API externa.

Para habilitar a integração com um provedor compatível com a API da OpenAI, siga os passos abaixo.

### 8.1. Criar o arquivo de configuração

No Windows CMD:

```cmd
copy .env.example .env
```

### 8.2. Configurar as variáveis

Abra o arquivo `.env` e configure:

```env
OPENAI_API_KEY=sua_chave_de_api
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
```

Substitua os valores pelos dados correspondentes ao provedor escolhido.

- `OPENAI_API_KEY`: chave de autenticação do serviço.
- `OPENAI_BASE_URL`: endereço-base da API.
- `OPENAI_MODEL`: modelo de linguagem utilizado.

A integração depende de uma chave válida, de um provedor acessível e de conexão com a internet.

**Importante:** o arquivo `.env` contém informações privadas e não deve ser enviado ao GitHub. Utilize o `.env.example` apenas como modelo de configuração.

Sem uma configuração válida de API, a aplicação utiliza o mecanismo de síntese local.

## 9. Funcionalidades da Aplicação

A plataforma está organizada em sete áreas principais:

1. **Dataset:** visualização da base de dados, dicionário de variáveis e informações de integridade.
2. **Análise Exploratória:** exploração das características dos registros e visualizações estatísticas.
3. **Treinamento:** treinamento dos algoritmos de Machine Learning.
4. **Comparação dos Modelos:** comparação de métricas, matrizes de confusão e curvas ROC.
5. **Predição:** simulação de cenários e classificação das ocorrências.
6. **Análise IA:** interpretação dos resultados, importância das variáveis, comparação dos algoritmos e geração de conteúdo analítico.
7. **Sobre o Projeto:** apresentação da equipe, metodologia e objetivos acadêmicos.

## 10. Testes Automatizados

O projeto possui testes automatizados para verificar o funcionamento dos componentes de carregamento de dados, pré-processamento e modelos.

Para executar todos os testes, utilize:

```cmd
python -m pytest -v
```

Para verificar a integridade das dependências instaladas:

```cmd
python -m pip check
```

## 11. Equipe do Projeto

**Guilherme Vinicius Mello de Lima**
Prontuário: CG3028461

**Luiz Gustavo Alves dos Santos**
Prontuário: CG302900X

**Instituição:** Instituto Federal de Educação, Ciência e Tecnologia de São Paulo (IFSP)
**Câmpus:** Caraguatatuba
**Curso:** Análise e Desenvolvimento de Sistemas (ADS)

## 12. Limitações e Considerações Éticas

O PLANECRASH ANALYTICS é uma ferramenta acadêmica de análise retrospectiva de registros históricos de acidentes aeronáuticos.

A classificação realizada pelos modelos representa padrões identificados nos dados utilizados durante o treinamento. As probabilidades apresentadas são estimativas dos classificadores e não garantem resultados reais.

As variáveis utilizadas podem incluir informações conhecidas somente durante ou após a ocorrência do acidente. Portanto, o sistema não deve ser interpretado como uma ferramenta de previsão antecipada de acidentes ou de avaliação operacional de segurança de voo.

As importâncias das variáveis representam associações utilizadas pelos modelos, não relações causais.

A aplicação não possui certificação aeronáutica, não substitui investigações oficiais ou laudos periciais e não deve ser utilizada para navegação aérea ou tomada de decisões operacionais reais.

## 13. Repositório

O código-fonte, os arquivos do projeto e a documentação estão disponíveis no GitHub:

[https://github.com/GuilhermeViniciusMellodeLima/planecrash-analytics](https://github.com/GuilhermeViniciusMellodeLima/planecrash-analytics)

---

**PLANECRASH ANALYTICS — Projeto acadêmico de Ciência de Dados, Machine Learning e Inteligência Artificial.**
