## 5. Resultados e Discussão

### 5.1. Desempenho comparativo dos modelos

A Tabela 1 apresenta as principais métricas de avaliação obtidas no conjunto de teste (\(n = 5.515\)) para os três algoritmos estudados. As métricas foram calculadas a partir das predições binárias, considerando a classe 0 como acidentes sem vítimas e a classe 1 como acidentes fatais.

| Modelo | Acurácia | Precisão | Recall | F1-Score | ROC-AUC | Especificidade | Score Composto |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Regressão Logística | 0,7008 | 0,7729 | 0,6804 | 0,7237 | 0,7888 | 0,7285 | 0,7235 |
| Árvore de Decisão | 0,7171 | 0,7735 | 0,7195 | 0,7455 | 0,8092 | 0,7140 | 0,7489 |
| Random Forest | **0,7251** | 0,7671 | **0,7506** | **0,7588** | **0,8141** | 0,6905 | **0,7651** |

Observa-se que o modelo Random Forest apresentou a maior acurácia (0,7251), o maior Recall (0,7506), o maior F1-Score (0,7588), o maior ROC-AUC (0,8141) e o maior Score Composto (0,7651). Entretanto, sua precisão (0,7671) foi ligeiramente inferior à dos demais modelos, sendo que a Árvore de Decisão alcançou 0,7735 e a Regressão Logística, 0,7729.

O Recall mais elevado do Random Forest indica maior capacidade de identificar corretamente os acidentes pertencentes à classe 1 entre os modelos avaliados. O F1-Score, por sua vez, demonstra o melhor equilíbrio entre precisão e Recall para esse algoritmo. Esses resultados justificam uma análise conjunta das métricas, uma vez que o desempenho superior em determinados indicadores não implica necessariamente superioridade em todos eles.

### 5.2. Interpretação das matrizes de confusão

A Tabela 2 apresenta as quantidades de Verdadeiros Negativos (TN), Falsos Positivos (FP), Falsos Negativos (FN) e Verdadeiros Positivos (TP) obtidas por cada algoritmo no conjunto de teste.

| Modelo | TN | FP | FN | TP |
|:--|--:|--:|--:|--:|
| Regressão Logística | 1.704 | 635 | 1.015 | 2.161 |
| Árvore de Decisão | 1.670 | 669 | 891 | 2.285 |
| Random Forest | 1.615 | 724 | 792 | 2.384 |

A distribuição real das classes no conjunto de teste foi composta por 2.339 registros da classe 0 (42,41%) e 3.176 registros da classe 1 (57,59%).

Os elementos da matriz de confusão possuem as seguintes interpretações:

- **Verdadeiros Negativos (TN):** correspondem aos registros de acidentes sem vítimas corretamente classificados como pertencentes à classe 0.
- **Falsos Positivos (FP):** representam registros sem vítimas classificados incorretamente como acidentes fatais. Esses erros indicam classificações positivas indevidas.
- **Falsos Negativos (FN):** representam acidentes fatais classificados incorretamente como acidentes sem vítimas. Esses erros são particularmente relevantes para a avaliação do modelo, pois correspondem à não identificação de registros pertencentes à classe de interesse.
- **Verdadeiros Positivos (TP):** correspondem aos acidentes fatais corretamente identificados pelo modelo.

A relação entre Recall e as quantidades de verdadeiros positivos e falsos negativos é expressa pela seguinte fórmula:

\[
\text{Recall} = \frac{TP}{TP + FN}
\]

Dessa forma, quanto maior o número de falsos negativos em relação ao total de registros positivos, menor será o Recall. O Random Forest apresentou 792 falsos negativos, a menor quantidade entre os três algoritmos, resultando no maior Recall (0,7506). Em comparação, a Regressão Logística registrou 1.015 falsos negativos e apresentou Recall de 0,6804, enquanto a Árvore de Decisão obteve 891 falsos negativos e Recall de 0,7195.

Em relação aos falsos positivos, o Random Forest apresentou 724 ocorrências, contra 635 na Regressão Logística e 669 na Árvore de Decisão. Portanto, embora tenha identificado uma quantidade maior de acidentes fatais, também classificou incorretamente mais registros da classe 0 como pertencentes à classe 1.

Esse comportamento evidencia um compromisso entre a identificação dos registros positivos e a ocorrência de classificações positivas indevidas. No contexto experimental deste estudo, o Random Forest apresentou o melhor resultado em Recall e o menor número de falsos negativos, embora tenha registrado o maior número de falsos positivos. Essa característica deve ser considerada na interpretação dos resultados e na definição dos objetivos de eventuais aplicações futuras.

### 5.3. Justificativa da escolha do modelo pelo Score Composto

A seleção do modelo final foi realizada por meio do **Score Composto**, um indicador calculado a partir da média aritmética ponderada de quatro métricas de avaliação: Recall, F1-Score, ROC-AUC e Precisão. Os pesos utilizados foram definidos na implementação do projeto, conforme a seguinte distribuição:

- Recall: 40%;
- F1-Score: 30%;
- ROC-AUC: 15%;
- Precisão: 15%.

A fórmula aplicada foi:

\[
\text{Score Composto} =
0{,}40 \times \text{Recall}
+ 0{,}30 \times \text{F1-Score}
+ 0{,}15 \times \text{ROC-AUC}
+ 0{,}15 \times \text{Precisão}
\]

A acurácia é apresentada na tabela comparativa, mas não participa diretamente do cálculo do Score Composto. A atribuição do maior peso ao Recall representa uma decisão metodológica do projeto, com o objetivo de priorizar a identificação correta dos registros classificados como acidentes fatais.

Conforme os resultados apresentados na Tabela 1, o Random Forest obteve o maior Score Composto (0,7651), seguido pela Árvore de Decisão (0,7489) e pela Regressão Logística (0,7235).

A escolha do Random Forest como modelo final fundamenta-se nos seguintes resultados:

1. **Maior Score Composto:** apresentou o melhor desempenho segundo o critério ponderado estabelecido para a comparação dos algoritmos.
2. **Maior Recall:** alcançou 75,06%, indicando maior capacidade de identificar corretamente os acidentes fatais entre os modelos avaliados.
3. **Maior F1-Score:** obteve 75,88%, demonstrando o melhor equilíbrio entre precisão e Recall.
4. **Maior ROC-AUC:** apresentou 81,41%, alcançando o melhor resultado entre os algoritmos na avaliação da capacidade de discriminação entre as classes.

É importante destacar que o Random Forest não apresentou a maior precisão. Nesse indicador, a Árvore de Decisão alcançou 77,35%, seguida pela Regressão Logística, com 77,29%, enquanto o Random Forest obteve 76,71%. Portanto, sua seleção não ocorreu por superioridade em todas as métricas, mas pelo melhor desempenho conjunto segundo os pesos definidos no Score Composto, especialmente em Recall e F1-Score.

Dessa forma, o Random Forest foi selecionado como modelo final do PLANECRASH Analytics por apresentar o maior resultado no critério de avaliação previamente estabelecido, considerando os objetivos metodológicos da investigação.

### 5.4. Importância das variáveis

A análise da importância das variáveis foi realizada separadamente para cada algoritmo, respeitando as características dos indicadores produzidos por cada modelo.

**Regressão Logística**

Na Regressão Logística, os coeficientes estimados apresentam sinais positivos ou negativos, indicando a direção da associação entre cada variável explicativa e a probabilidade estimada de ocorrência da classe 1. Como exemplos, destacam-se os coeficientes positivos de *crash_site_Destroyed* (+1,8245) e *crash_site_Mountains* (+1,6045), enquanto *aircraft_Airbus A300* (-1,9214) e *flight_phase_Desconhecido* (-1,7483) apresentaram coeficientes negativos.

Em termos estatísticos, coeficientes positivos estão associados ao aumento das log-odds da classe 1, enquanto coeficientes negativos estão associados à sua redução, considerando as demais variáveis do modelo. Essa interpretação deve considerar a codificação das variáveis e as categorias de referência utilizadas no pré-processamento. Os coeficientes representam associações estimadas pelo modelo e não estabelecem relações de causa e efeito entre as características registradas e a ocorrência de acidentes fatais.

**Árvore de Decisão**

Na Árvore de Decisão, a importância das variáveis foi obtida por meio da redução da impureza dos nós utilizada nas divisões da árvore. A variável com maior importância foi *total_on_board* (0,4832), seguida por *crash_site_Airport (less than 10 km from airport)* (0,1809) e *yom* (0,0679).

Outras variáveis também apresentaram participação no processo de classificação, como *crew_on_board* (0,0613) e *crash_site_Mountains* (0,0573). Esses valores representam a contribuição relativa dos atributos para as divisões realizadas durante o treinamento, não indicando necessariamente uma influência independente ou causal sobre a classe prevista.

**Random Forest**

No Random Forest, a importância das variáveis também foi calculada a partir da redução de impureza, considerando o conjunto de árvores que compõem o modelo. A variável *total_on_board* apresentou a maior importância (0,2481), seguida por *crew_on_board* (0,2021) e *crash_site_Mountains* (0,0953).

Outros atributos relevantes foram *crash_site_Airport (less than 10 km from airport)* (0,0839) e *flight_phase_Flight* (0,0534). Esses resultados indicam quais variáveis contribuíram mais para as divisões realizadas pelo algoritmo durante o treinamento, mas não permitem estabelecer relações causais.

**Análise das variáveis relacionadas**

É importante observar que *total_on_board*, *crew_on_board* e *passengers_on_board* são variáveis estruturalmente relacionadas, uma vez que o total de pessoas a bordo corresponde à soma da tripulação e dos passageiros. Assim, a importância atribuída a esses atributos não deve ser interpretada como contribuição independente de cada variável.

A presença de informações sobrepostas pode influenciar a distribuição da importância entre atributos relacionados. Em estudos futuros, recomenda-se avaliar a redundância entre essas variáveis por meio de análises de correlação, seleção de atributos e comparações entre diferentes configurações de entrada. Essas análises podem contribuir para compreender melhor a influência das variáveis na capacidade de classificação dos modelos.

### 5.5. Limitações metodológicas

A presente investigação apresenta limitações que devem ser consideradas durante a interpretação dos resultados e na avaliação da possibilidade de generalização dos modelos desenvolvidos.

1. **Qualidade dos registros:** os dados históricos de acidentes aéreos podem conter informações incompletas, erros de preenchimento ou inconsistências entre fontes. Variáveis como *crash_site* e *flight_phase* dependem da qualidade dos registros disponíveis, o que pode introduzir ruídos e afetar o desempenho dos algoritmos.

2. **Representatividade da base histórica:** o conjunto de treinamento, composto por 22.057 amostras, e o conjunto de teste, composto por 5.515 amostras, representam registros históricos de acidentes ocorridos em diferentes períodos e regiões. Entretanto, essa distribuição pode não contemplar integralmente mudanças nas tecnologias de aeronaves, nos procedimentos operacionais e nas regulamentações da aviação, limitando a generalização dos resultados para outros contextos.

3. **Vieses potenciais:** a coleta de dados históricos pode estar sujeita a vieses de registro, uma vez que determinados acidentes podem possuir documentação mais detalhada do que outros. Diferenças na disponibilidade e na qualidade das informações podem influenciar os padrões identificados pelos modelos e, consequentemente, os resultados da classificação.

4. **Desbalanceamento das classes:** no conjunto de treinamento, a classe 0 apresentou 9.356 registros, enquanto a classe 1 apresentou 12.701 registros. Embora tenha sido utilizado o parâmetro *class_weight* para considerar a distribuição das classes durante o treinamento, a diferença entre as quantidades de registros permanece relevante para a avaliação dos resultados. No conjunto de teste, foram registrados 792 falsos negativos pelo Random Forest, evidenciando que o modelo não identificou corretamente todos os registros pertencentes à classe de acidentes fatais.

5. **Natureza retrospectiva do estudo:** as variáveis utilizadas incluem informações relacionadas às características e às circunstâncias dos acidentes, como *crash_site* e *flight_phase*. Parte dessas informações pode ser registrada durante ou após a ocorrência do evento. Dessa forma, o estudo possui natureza retrospectiva e seus resultados não demonstram a capacidade de prever operacionalmente acidentes antes de sua ocorrência. A utilização do modelo em cenários de previsão antecipada exigiria variáveis efetivamente disponíveis antes do evento e uma avaliação metodológica específica.

6. **Interpretação da importância das variáveis:** nos modelos de árvore, a importância dos atributos representa sua contribuição para as divisões realizadas durante o treinamento, mas não quantifica efeitos causais. Da mesma forma, os coeficientes da Regressão Logística representam associações estatísticas condicionadas às variáveis utilizadas. Portanto, a presença de atributos com elevada importância não significa que sua alteração reduziria a probabilidade de ocorrência de acidentes.

Em síntese, os resultados demonstram que o Random Forest apresentou o melhor desempenho segundo o Score Composto, além de obter os maiores valores de acurácia, Recall, F1-Score e ROC-AUC entre os algoritmos avaliados. Entretanto, a maior precisão foi registrada pela Árvore de Decisão. Esses resultados demonstram que a seleção do modelo envolve a avaliação conjunta de diferentes métricas, considerando os objetivos metodológicos definidos para o projeto.

A interpretação das variáveis deve ser realizada com cautela, reconhecendo a natureza associativa dos indicadores e as limitações inerentes ao conjunto de dados histórico. Para trabalhos futuros, recomenda-se explorar fontes de dados adicionais, avaliar estratégias alternativas de balanceamento, investigar a redundância entre variáveis relacionadas e realizar testes em diferentes conjuntos de dados. Essas iniciativas poderão contribuir para aprimorar a robustez, a capacidade de generalização e a confiabilidade dos modelos desenvolvidos.