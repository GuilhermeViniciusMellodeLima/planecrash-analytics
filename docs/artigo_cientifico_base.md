# Classificação Retrospectiva da Gravidade de Acidentes Aeronáuticos Utilizando Modelos Supervisionados de Aprendizado de Máquina e Explicabilidade Assistida por LLM

**Guilherme Vinicius Mello de Lima**  
**Luiz Gustavo Alves dos Santos**  

Instituto Federal de Educação, Ciência e Tecnologia de São Paulo (IFSP)  
Câmpus Caraguatatuba  
Curso Superior de Tecnologia em Análise e Desenvolvimento de Sistemas

---

## Resumo

Este trabalho apresenta o desenvolvimento de uma aplicação de aprendizado de máquina voltada à classificação retrospectiva do desfecho de acidentes aeronáuticos, considerando a ocorrência ou não de vítimas fatais. Para isso, foi utilizado um conjunto de dados históricos contendo 27.598 registros e 28 atributos, dos quais 26 registros sem informação sobre o desfecho foram removidos durante o pré-processamento. Foram implementados e comparados três algoritmos supervisionados: Regressão Logística, Árvore de Decisão e Random Forest. A metodologia incluiu tratamento de valores ausentes, identificação de inconsistências, seleção de atributos e prevenção de vazamento de dados (*data leakage*). Os dados foram divididos de maneira estratificada em 80% para treinamento e 20% para teste, resultando em 22.057 registros de treinamento e 5.515 de teste. O Random Forest apresentou o melhor desempenho geral, alcançando acurácia de 72,57%, precisão de 76,85%, recall de 74,94%, F1-Score de 75,88% e ROC-AUC de 81,32%. Os resultados foram integrados a uma aplicação desenvolvida com Streamlit e Plotly, que permite visualizar métricas, comparar modelos e apresentar interpretações textuais assistidas por modelos de linguagem. Conclui-se que os algoritmos conseguem identificar padrões estatísticos nos registros históricos, embora os resultados não representem uma ferramenta de previsão operacional ou de avaliação de segurança de voos em tempo real.

**Palavras-chave:** Aprendizado de Máquina; Acidentes Aeronáuticos; Classificação Binária; Random Forest; Inteligência Artificial.

---

## 1. Introdução

A análise de acidentes aeronáuticos envolve a investigação de diferentes fatores relacionados à operação, às características das aeronaves e às circunstâncias dos eventos. A quantidade de informações históricas disponíveis permite explorar técnicas computacionais capazes de identificar padrões e relações estatísticas entre os atributos registrados e os desfechos dos acidentes.

Nesse contexto, técnicas de aprendizado de máquina podem ser utilizadas para desenvolver modelos de classificação capazes de analisar registros históricos e estimar a probabilidade de ocorrência de determinados resultados. Entre as possibilidades está a classificação de acidentes conforme a presença ou ausência de vítimas fatais.

O presente trabalho propõe o desenvolvimento de uma aplicação que utiliza algoritmos supervisionados para classificar o desfecho de acidentes aeronáuticos registrados em uma base histórica. O objetivo não é prever a ocorrência de acidentes nem determinar antecipadamente a gravidade de um voo em andamento, mas avaliar a capacidade dos modelos de reconhecer padrões presentes nos registros utilizados durante o treinamento.

Foram selecionados três algoritmos para comparação: Regressão Logística, Árvore de Decisão e Random Forest. A escolha permite avaliar abordagens com características distintas, desde modelos lineares até métodos baseados em árvores e conjuntos de classificadores.

Além da implementação dos modelos, o projeto contempla uma interface interativa para apresentação dos resultados, comparação de métricas e interpretação textual dos dados. Para isso, foram utilizadas as bibliotecas Streamlit e Plotly, além de recursos de modelos de linguagem de grande escala (*Large Language Models* — LLMs) como apoio à explicação dos resultados.

É importante destacar que alguns atributos disponíveis na base, como o local do acidente e a fase do voo registrada, podem ser documentados durante ou após o evento. Portanto, embora o projeto adote medidas para evitar vazamento direto do atributo-alvo, os dados não devem ser interpretados como um conjunto de informações necessariamente disponíveis antes de um acidente.

## 2. Fundamentação Teórica

### 2.1 Aprendizado de Máquina Supervisionado

O aprendizado de máquina supervisionado consiste em treinar algoritmos utilizando exemplos que possuem atributos de entrada e resultados conhecidos. Durante o treinamento, o algoritmo identifica padrões que relacionam os atributos ao resultado esperado, permitindo posteriormente classificar novos registros.

Neste projeto, o problema foi definido como uma classificação binária. A variável-alvo representa o desfecho registrado do acidente, distinguindo eventos com vítimas fatais daqueles sem vítimas fatais.

### 2.2 Regressão Logística

A Regressão Logística é um algoritmo utilizado em problemas de classificação, especialmente quando a variável de saída possui duas categorias. O modelo calcula uma probabilidade associada à ocorrência de uma classe por meio de uma função logística.

Sua utilização neste trabalho permite estabelecer uma referência inicial de desempenho (*baseline*), possibilitando comparar os resultados com algoritmos capazes de representar relações não lineares.

### 2.3 Árvore de Decisão

A Árvore de Decisão realiza classificações por meio de uma estrutura hierárquica de decisões. Em cada nó, o algoritmo seleciona um atributo e uma condição para dividir os registros em grupos progressivamente mais específicos.

Uma de suas principais vantagens é a facilidade de interpretação da lógica de classificação. Entretanto, árvores muito complexas podem apresentar sobreajuste (*overfitting*), aprendendo características específicas dos dados de treinamento que não se generalizam adequadamente.

### 2.4 Random Forest

O Random Forest é um algoritmo baseado na combinação de múltiplas árvores de decisão. Cada árvore é treinada utilizando amostras e subconjuntos de atributos, e o resultado final é obtido pela agregação das previsões individuais.

Essa abordagem tende a reduzir a variância em comparação com uma árvore isolada e pode representar relações complexas entre os atributos. O algoritmo foi proposto por Breiman (2001) e constitui uma das principais abordagens utilizadas neste trabalho.

## 3. Metodologia

### 3.1 Conjunto de Dados

O conjunto de dados utilizado foi obtido na plataforma Hugging Face, por meio do repositório `MauroPello/planecrashdata`.

A base original contém 27.598 registros e 28 atributos relacionados a acidentes aeronáuticos. Entre as informações disponíveis estão características da aeronave, quantidade de pessoas a bordo, fase do voo, tipo de operação e local do acidente.

Durante a preparação dos dados, foram identificados 26 registros sem informação válida para a variável-alvo `total_fatalities`. Como não seria possível determinar a classe desses registros, eles foram removidos.

Após essa etapa, foram utilizados 27.572 registros válidos.

A distribuição das classes foi:

| Classe | Registros | Proporção |
|---|---:|---:|
| Acidentes sem vítimas fatais | 11.695 | 42,42% |
| Acidentes com vítimas fatais | 15.877 | 57,58% |
| **Total** | **27.572** | **100%** |

A diferença entre as quantidades das classes caracteriza um conjunto moderadamente desbalanceado. Para reduzir o impacto dessa diferença durante o treinamento, foi utilizado o parâmetro `class_weight='balanced'` nos classificadores.

### 3.2 Definição da Variável-Alvo

A variável `total_fatalities` foi utilizada para construir o atributo-alvo binário.

Os registros foram classificados em duas categorias:

- Classe 0: acidente sem vítimas fatais;
- Classe 1: acidente com uma ou mais vítimas fatais.

Os atributos diretamente relacionados ao resultado do acidente, como `crew_fatalities`, `passengers_fatalities`, `other_fatalities` e `survivors`, foram excluídos das variáveis de entrada.

Essa exclusão foi necessária para evitar que informações diretamente relacionadas ao desfecho fossem utilizadas pelos modelos para tentar reproduzir a própria variável-alvo.

### 3.3 Seleção de Atributos

Após a análise dos dados e a aplicação das regras de prevenção de vazamento, foram selecionados os seguintes atributos:

**Atributos numéricos:**

- `crew_on_board`: quantidade de tripulantes a bordo;
- `passengers_on_board`: quantidade de passageiros a bordo;
- `yom`: ano de fabricação da aeronave;
- `total_on_board`: quantidade total de pessoas a bordo.

**Atributos categóricos:**

- `flight_phase`: fase do voo;
- `aircraft`: modelo ou tipo de aeronave;
- `flight_type`: tipo de operação;
- `region`: região;
- `crash_site`: local do acidente.

A seleção foi baseada na disponibilidade e na relevância dos atributos para a análise dos registros históricos.

Embora esses atributos não incluam diretamente os campos utilizados para determinar o desfecho, alguns deles podem ser conhecidos somente durante ou após o acidente. Por esse motivo, a seleção evita vazamento direto do alvo, mas não estabelece que todas as variáveis estejam disponíveis antes da ocorrência do evento.

### 3.4 Pré-processamento

O pré-processamento foi desenvolvido utilizando recursos da biblioteca Scikit-Learn, organizados em pipelines de transformação.

As principais etapas foram:

1. Identificação e tratamento de valores ausentes;
2. Identificação de valores inconsistentes;
3. Separação dos atributos numéricos e categóricos;
4. Imputação dos valores ausentes;
5. Padronização dos atributos numéricos;
6. Codificação dos atributos categóricos.

Para os atributos numéricos, foi utilizada a imputação pela mediana, seguida da padronização por meio do `StandardScaler`.

Para os atributos categóricos, foi utilizada a imputação com o valor constante "Desconhecido", seguida da codificação `OneHotEncoder`, com tratamento de categorias desconhecidas e frequência mínima de 15 ocorrências.

Também foram estabelecidas regras para identificar valores potencialmente inconsistentes, como anos de fabricação anteriores a 1900 ou posteriores a 2026, quantidades de tripulantes superiores a 50 e quantidades de passageiros superiores a 853. Esses valores foram tratados como ausentes para posterior imputação.

O atributo `total_on_board` foi calculado a partir da soma das quantidades de tripulantes e passageiros. Como consequência, esse atributo apresenta relação direta com outras duas variáveis numéricas utilizadas no modelo, aspecto considerado na interpretação da importância dos atributos.

Uma medida importante para evitar vazamento de dados foi ajustar os transformadores exclusivamente com os dados de treinamento. Os dados de teste foram submetidos às transformações já ajustadas, sem participar do processo de aprendizagem dos parâmetros do pré-processamento.

### 3.5 Divisão dos Dados

A base foi dividida em dois subconjuntos:

- 80% para treinamento;
- 20% para teste.

Foi utilizada a função `train_test_split`, com `random_state=42` e divisão estratificada por classe (`stratify=y`).

A divisão resultou em:

| Subconjunto | Registros |
|---|---:|
| Treinamento | 22.057 |
| Teste | 5.515 |
| **Total** | **27.572** |

A estratificação foi utilizada para preservar aproximadamente a mesma proporção de classes nos dois subconjuntos.

O conjunto de teste permaneceu separado do ajuste dos modelos e foi utilizado para avaliar o desempenho em registros não utilizados durante o treinamento.

### 3.6 Configuração dos Algoritmos

Os três classificadores foram configurados com os seguintes parâmetros:

**Regressão Logística:**

- `max_iter=1000`;
- `random_state=42`;
- `class_weight='balanced'`.

**Árvore de Decisão:**

- `max_depth=10`;
- `min_samples_split=20`;
- `min_samples_leaf=10`;
- `random_state=42`;
- `class_weight='balanced'`.

**Random Forest:**

- `n_estimators=100`;
- `max_depth=15`;
- `min_samples_split=15`;
- `min_samples_leaf=5`;
- `random_state=42`;
- `class_weight='balanced'`;
- `n_jobs=-1`.

Os parâmetros foram definidos para estabelecer configurações controladas e permitir a comparação entre os três algoritmos.

### 3.7 Métricas de Avaliação

A avaliação dos modelos foi realizada por meio das seguintes métricas:

**Acurácia:** representa a proporção de classificações corretas em relação ao total de registros avaliados.

**Precisão:** representa a proporção de previsões positivas que realmente pertencem à classe positiva.

**Recall:** representa a proporção de registros positivos reais que foram corretamente identificados pelo modelo.

**F1-Score:** corresponde à média harmônica entre precisão e recall, permitindo avaliar conjuntamente essas duas métricas.

**ROC-AUC:** representa a capacidade do modelo de distinguir as classes considerando diferentes limiares de classificação.

Além dessas métricas, foi utilizada a matriz de confusão para identificar verdadeiros positivos, verdadeiros negativos, falsos positivos e falsos negativos.

### 3.8 Critério de Seleção do Melhor Modelo

Para estabelecer uma comparação geral entre os classificadores, foi adotado um score composto, calculado a partir de uma combinação ponderada de quatro métricas:

\[
S = 0,40R + 0,30F1 + 0,15AUC + 0,15P
\]

Em que:

- \(R\) representa o Recall;
- \(F1\) representa o F1-Score;
- \(AUC\) representa o ROC-AUC;
- \(P\) representa a Precisão.

O Recall recebeu o maior peso por representar a capacidade de identificar os registros que pertencem à classe de acidentes com vítimas fatais. Essa escolha prioriza a redução de falsos negativos, embora não elimine a importância das demais métricas.

O modelo com maior score composto foi selecionado como o melhor segundo o critério estabelecido neste trabalho.

## 4. Resultados e Discussão

### 4.1 Comparação dos Modelos

Após o treinamento e a avaliação dos três algoritmos no conjunto de teste, foram obtidos os seguintes resultados:

| Modelo | Acurácia | Precisão | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Regressão Logística | 70,10% | 77,30% | 68,07% | 72,39% | 78,88% |
| Árvore de Decisão | 71,71% | 77,35% | 71,95% | 74,55% | 80,94% |
| Random Forest | **72,57%** | 76,85% | **74,94%** | **75,88%** | **81,32%** |

O Random Forest apresentou os melhores resultados em acurácia, recall, F1-Score e ROC-AUC.

A Regressão Logística apresentou a maior precisão, com 77,30%, enquanto a Árvore de Decisão obteve 77,35%. Apesar disso, o Random Forest apresentou melhor equilíbrio entre as métricas, especialmente pela combinação de recall e F1-Score.

Em comparação com a Regressão Logística, o Random Forest apresentou um aumento de 6,87 pontos percentuais no Recall, indicando maior capacidade de identificar os registros de acidentes com vítimas fatais.

### 4.2 Análise da Matriz de Confusão

O Random Forest foi selecionado como o melhor modelo segundo o score composto. Sua matriz de confusão no conjunto de teste apresentou os seguintes resultados:

| Classificação real / prevista | Sem vítimas fatais | Com vítimas fatais |
|---|---:|---:|
| Sem vítimas fatais | 1.622 | 717 |
| Com vítimas fatais | 796 | 2.380 |

Os resultados podem ser interpretados da seguinte maneira:

- **Verdadeiros negativos (TN):** 1.622 registros sem vítimas fatais classificados corretamente;
- **Falsos positivos (FP):** 717 registros sem vítimas fatais classificados incorretamente como acidentes com vítimas fatais;
- **Falsos negativos (FN):** 796 registros com vítimas fatais classificados incorretamente como acidentes sem vítimas fatais;
- **Verdadeiros positivos (TP):** 2.380 registros com vítimas fatais classificados corretamente.

A quantidade de falsos negativos merece atenção, pois representa registros com vítimas fatais que não foram identificados corretamente pelo modelo. Em uma aplicação hipotética de apoio à análise, esse tipo de erro poderia levar a uma interpretação equivocada da gravidade do evento.

Os falsos positivos também representam uma limitação, pois indicam situações em que o modelo classificou incorretamente um acidente sem vítimas fatais como pertencente à classe positiva.

Portanto, embora o Random Forest tenha apresentado o melhor desempenho geral, seus resultados demonstram que ainda existem erros relevantes de classificação. O modelo não deve ser utilizado isoladamente para decisões operacionais ou de segurança.

### 4.3 Importância das Variáveis no Random Forest

Para compreender quais atributos mais contribuíram para as decisões do Random Forest, foi analisada a importância das variáveis disponibilizada pelo próprio algoritmo.

Os cinco atributos com maior importância relativa foram:

| Atributo | Importância |
|---|---:|
| `total_on_board` | 24,70% |
| `crew_on_board` | 20,57% |
| `crash_site_Mountains` | 9,22% |
| `crash_site_Airport (less than 10 km from airport)` | 8,68% |
| `flight_phase_Flight` | 5,15% |

Os resultados indicam que as variáveis relacionadas à quantidade de pessoas a bordo apresentaram a maior importância relativa no modelo. Em seguida, destacaram-se categorias relacionadas ao local do acidente e à fase do voo.

É importante observar que `total_on_board` é calculado a partir da soma de `crew_on_board` e `passengers_on_board`. Dessa forma, existe sobreposição de informação entre essas variáveis, o que deve ser considerado na interpretação dos resultados.

A importância apresentada pelo Random Forest representa a contribuição relativa dos atributos na estrutura de decisão do conjunto de árvores. Ela não demonstra, por si só, que determinada característica causa um aumento ou uma redução na quantidade de vítimas.

Da mesma forma, a importância atribuída a categorias como montanhas ou proximidade de aeroportos não permite concluir que esses locais sejam, isoladamente, responsáveis por determinados desfechos. Para investigar relações causais seriam necessárias análises adicionais e controles específicos.

Assim, os resultados desta seção devem ser interpretados como indicadores de relevância estatística dentro do modelo treinado, e não como explicações causais dos acidentes aeronáuticos.

### 4.4 Avaliação da Generalização

Além das métricas do conjunto de teste, foram analisados os valores de ROC-AUC obtidos durante o treinamento e a avaliação dos modelos:

| Modelo | ROC-AUC Treinamento | ROC-AUC Teste |
|---|---:|---:|
| Regressão Logística | 80,68% | 78,88% |
| Árvore de Decisão | 84,09% | 80,94% |
| Random Forest | 83,51% | 81,32% |

As diferenças entre os resultados de treinamento e teste indicam uma redução de desempenho na avaliação de dados não utilizados durante o ajuste dos modelos, comportamento esperado em processos de generalização.

No Random Forest, a diferença entre as duas métricas foi de 2,19 pontos percentuais. Esse resultado não indica, isoladamente, um problema grave de sobreajuste, mas também não comprova ausência de *overfitting*.

Uma avaliação mais abrangente da capacidade de generalização poderia incluir validação cruzada, análise de diferentes divisões dos dados e validação com registros de períodos distintos.

## 5. Aplicação e Explicabilidade Assistida por Modelos de Linguagem

Os modelos treinados foram integrados a uma aplicação interativa desenvolvida com Streamlit e Plotly.

A aplicação tem como finalidade facilitar a visualização e a interpretação dos resultados obtidos durante os experimentos. Entre os recursos apresentados estão:

- Visualização das métricas de desempenho;
- Comparação entre os três algoritmos;
- Apresentação da matriz de confusão;
- Análise da importância das variáveis;
- Consulta aos resultados do modelo selecionado;
- Apresentação de explicações textuais sobre os resultados.

Também foi considerada a utilização de modelos de linguagem de grande escala (*Large Language Models* — LLMs) como recurso complementar para transformar informações numéricas em explicações textuais mais acessíveis.

Nesse contexto, o LLM atua como ferramenta de apoio à interpretação dos resultados já calculados pelos modelos de aprendizado de máquina. Ele não realiza o treinamento dos classificadores nem substitui as métricas estatísticas utilizadas na avaliação.

As explicações textuais devem permanecer vinculadas aos dados efetivamente produzidos pelo sistema, evitando a apresentação de métricas ou conclusões sem suporte nos resultados experimentais.

A utilização de LLMs não elimina a necessidade de análise crítica, pois modelos de linguagem podem produzir interpretações imprecisas. Dessa forma, as informações geradas devem ser entendidas como apoio à compreensão dos resultados, e não como validação científica independente.

## 6. Considerações Finais

Este trabalho apresentou o desenvolvimento de uma aplicação de aprendizado de máquina para classificação retrospectiva do desfecho de acidentes aeronáuticos, considerando a ocorrência ou não de vítimas fatais.

Foram implementados três algoritmos supervisionados: Regressão Logística, Árvore de Decisão e Random Forest. Os modelos foram avaliados utilizando um conjunto de teste separado durante a etapa de treinamento, com métricas de acurácia, precisão, recall, F1-Score e ROC-AUC.

Entre os algoritmos avaliados, o Random Forest apresentou o melhor resultado geral segundo o critério de seleção adotado, alcançando 72,57% de acurácia, 74,94% de recall, 75,88% de F1-Score e 81,32% de ROC-AUC.

A análise da importância das variáveis demonstrou maior relevância relativa dos atributos relacionados à quantidade de pessoas a bordo, seguidos por determinadas categorias de local do acidente e fase do voo. Entretanto, esses resultados representam relações utilizadas pelo modelo durante a classificação e não devem ser interpretados como relações causais.

A aplicação desenvolvida também demonstra como os resultados de modelos de aprendizado de máquina podem ser apresentados por meio de uma interface interativa, com recursos de visualização e explicação textual assistida por inteligência artificial.

Apesar dos resultados obtidos, existem limitações importantes. A qualidade das classificações depende da consistência dos registros históricos, da seleção dos atributos e da representatividade do conjunto de dados. Além disso, alguns atributos podem ser registrados durante ou após o acidente, impedindo que o modelo seja interpretado como um sistema de previsão de gravidade antes da ocorrência de um evento.

Como trabalhos futuros, destacam-se a avaliação dos modelos por validação cruzada, a investigação de diferentes limiares de classificação, a calibração das probabilidades, a ampliação da base de dados e a análise de atributos adicionais. Também seria necessário desenvolver e validar separadamente um conjunto de variáveis estritamente disponíveis antes do evento caso o objetivo futuro fosse investigar aplicações preditivas em contextos operacionais.

Conclui-se que o projeto atingiu seu objetivo de implementar, comparar e apresentar modelos supervisionados aplicados à análise retrospectiva de acidentes aeronáuticos, demonstrando o potencial dessas técnicas para identificar padrões estatísticos em bases históricas, respeitando as limitações dos dados e dos algoritmos empregados.

## Referências

BREIMAN, L. Random Forests. *Machine Learning*, v. 45, p. 5–32, 2001.

HASTIE, T.; TIBSHIRANI, R.; FRIEDMAN, J. *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*. 2. ed. New York: Springer, 2009.

PEDREGOSA, F. et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, v. 12, p. 2825–2830, 2011.

INTERNATIONAL CIVIL AVIATION ORGANIZATION (ICAO). *Safety Management Manual (SMM)*. 4. ed. Montreal: ICAO, 2018.

MAUROPELLO. *Plane Crash Data*. Hugging Face Datasets. Disponível em: https://huggingface.co/datasets/MauroPello/planecrashdata. Acesso em: 2 dez. 2026.