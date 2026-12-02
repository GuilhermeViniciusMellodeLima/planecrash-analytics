
"""
Módulo de Integração com Large Language Models (LLM)
PLANECRASH ANALYTICS

Interpreta resultados de Machine Learning, explica métricas
e gera textos acadêmicos fundamentados nos artefatos reais.

Compatível com API OpenAI e provedores compatíveis.
Inclui mecanismo local de síntese quando a API não está disponível.
"""

import os
from typing import Dict, Any, Optional

from dotenv import load_dotenv

load_dotenv()


def get_llm_config() -> Dict[str, Any]:
    """Retorna as configurações do LLM a partir das variáveis de ambiente."""

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv(
        "OPENAI_BASE_URL",
        "https://api.openai.com/v1"
    ).strip()
    model = os.getenv(
        "OPENAI_MODEL",
        "gpt-4o-mini"
    ).strip()

    is_configured = bool(
        api_key and not api_key.startswith("sua_chave")
    )

    return {
        "is_configured": is_configured,
        "api_key": api_key,
        "base_url": base_url,
        "model": model
    }


def query_llm(
    prompt: str,
    system_instruction: Optional[str] = None,
    context_data: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Executa uma consulta ao LLM ou utiliza a síntese local."""

    config = get_llm_config()

    default_system = (
        "Você é um especialista em Ciência de Dados, Machine Learning "
        "e análise estatística aplicada ao projeto PLANECRASH ANALYTICS.\n\n"
        "REGRAS OBRIGATÓRIAS:\n"
        "1. Nunca invente métricas, dados ou resultados.\n"
        "2. Utilize exclusivamente os dados fornecidos no contexto.\n"
        "3. Diferencie associação estatística, importância e causalidade.\n"
        "4. Não afirme que importância de variável demonstra causalidade.\n"
        "5. Explique Recall e sua relação com falsos negativos.\n"
        "6. Não considere falsos positivos irrelevantes.\n"
        "7. Respeite os valores reais do score composto.\n"
        "8. Utilize Português do Brasil e linguagem acadêmica.\n"
        "9. O projeto realiza classificação retrospectiva de registros "
        "históricos de acidentes aeronáuticos.\n"
        "10. Não apresente o modelo como ferramenta de previsão de "
        "acidentes ou de segurança operacional em tempo real.\n"
        "11. Informe limitações quando os dados não sustentarem "
        "determinada conclusão."
    )

    system_prompt = system_instruction or default_system
    full_prompt = prompt

    if context_data:
        full_prompt = (
            "--- ARTEFATOS E RESULTADOS REAIS DO PROJETO ---\n"
            f"{str(context_data)}\n\n"
            "--- SOLICITAÇÃO ---\n"
            f"{prompt}"
        )

    if not config["is_configured"]:
        return {
            "success": False,
            "fallback_used": True,
            "response": _generate_offline_synthesis(
                prompt,
                context_data
            ),
            "message": (
                "API não configurada. Exibindo análise local baseada "
                "nos resultados disponíveis."
            )
        }

    try:
        from openai import OpenAI

        client = OpenAI(
            api_key=config["api_key"],
            base_url=config["base_url"]
        )

        response = client.chat.completions.create(
            model=config["model"],
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": full_prompt
                }
            ],
            temperature=0.3,
            max_tokens=1800
        )

        return {
            "success": True,
            "fallback_used": False,
            "response": response.choices[0].message.content or "",
            "model_used": config["model"]
        }

    except Exception as e:
        return {
            "success": False,
            "fallback_used": True,
            "response": _generate_offline_synthesis(
                prompt,
                context_data
            ),
            "error_details": str(e),
            "message": (
                "Falha na comunicação com a API. "
                "Exibindo análise local."
            )
        }


def _format_percentage(value: Any) -> str:
    """Formata uma métrica percentual com segurança."""

    if isinstance(value, (int, float)):
        return f"{value:.2%}"

    return "não informado"


def _get_comparison_records(context_data: Dict[str, Any]) -> list:
    """Obtém a comparação dos modelos a partir dos artefatos."""

    comp = context_data.get("comparison_table", [])

    if hasattr(comp, "to_dict"):
        return comp.to_dict(orient="records")

    if isinstance(comp, list):
        return comp

    return []


def _get_confusion_records(context_data: Dict[str, Any]) -> list:
    """
    Localiza as matrizes de confusão armazenadas nos resultados.

    Procura nos agrupamentos mais comuns dos artefatos para não
    depender de uma única estrutura de armazenamento.
    """

    candidatos = [
        context_data.get("results", {}),
        context_data.get("models", {}),
        context_data
    ]

    matrizes = []

    for origem in candidatos:
        if not isinstance(origem, dict):
            continue

        for nome_modelo, dados in origem.items():
            if not isinstance(dados, dict):
                continue

            matriz = dados.get("confusion_matrix")

            if not isinstance(matriz, dict):
                continue

            valores = matriz.get("matrix")

            if (
                not isinstance(valores, list)
                or len(valores) != 2
                or not all(isinstance(linha, list) and len(linha) == 2
                           for linha in valores)
            ):
                continue

            # Evita adicionar o mesmo modelo duas vezes.
            if any(item["modelo"] == nome_modelo for item in matrizes):
                continue

            tn = matriz.get("tn", valores[0][0])
            fp = matriz.get("fp", valores[0][1])
            fn = matriz.get("fn", valores[1][0])
            tp = matriz.get("tp", valores[1][1])

            matrizes.append({
                "modelo": nome_modelo,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp)
            })

    return matrizes


def _generate_offline_synthesis(
    prompt: str,
    context_data: Optional[Dict[str, Any]]
) -> str:
    """Gera análise local baseada nos dados reais do projeto."""

    if not context_data:
        return (
            "### Síntese Analítica do Projeto PLANECRASH ANALYTICS\n\n"
            "O projeto compara três algoritmos supervisionados na "
            "classificação retrospectiva de registros históricos "
            "de acidentes aeronáuticos.\n\n"
            "Não foram fornecidos artefatos de treinamento nesta consulta. "
            "Portanto, não é possível apresentar métricas específicas.\n\n"
            "O estudo não constitui uma ferramenta de previsão "
            "operacional de acidentes."
        )

    diagnosis = context_data.get("diagnosis", {})
    records = _get_comparison_records(context_data)
    resultados = context_data.get("results", {})
    metadata = context_data.get("metadata", {})

    melhor_modelo = diagnosis.get(
        "melhor_modelo",
        "Não identificado"
    )

    score = _format_percentage(
        diagnosis.get("score_composto")
    )
    recall = _format_percentage(
        diagnosis.get("recall_vencedor")
    )
    f1 = _format_percentage(
        diagnosis.get("f1_vencedor")
    )
    auc = _format_percentage(
        diagnosis.get("auc_vencedor")
    )

    linhas_modelos = []

    for modelo in records:
        nome = modelo.get("Modelo", "Modelo não identificado")

        linhas_modelos.append(
            f"| {nome} | "
            f"{_format_percentage(modelo.get('Acurácia'))} | "
            f"{_format_percentage(modelo.get('Precisão'))} | "
            f"{_format_percentage(modelo.get('Recall'))} | "
            f"{_format_percentage(modelo.get('F1-Score'))} | "
            f"{_format_percentage(modelo.get('ROC-AUC'))} | "
            f"{_format_percentage(modelo.get('Score Composto'))} |"
        )

    tabela = "\n".join(linhas_modelos)

    # Importância das variáveis do Random Forest.
    importancias = (
        resultados.get("Random Forest", {}).get(
            "feature_importance",
            {}
        )
    )

    if isinstance(importancias, dict):
        ranking = sorted(
            importancias.items(),
            key=lambda item: item[1],
            reverse=True
        )
    else:
        ranking = []

    linhas_importancia = [
        f"- **{nome}**: {valor:.2%}"
        for nome, valor in ranking[:15]
        if isinstance(valor, (int, float))
    ]

    importancia_texto = (
        "\n".join(linhas_importancia)
        if linhas_importancia
        else "Importância das variáveis não disponível."
    )

    treino = metadata.get("train_samples", "não informado")
    teste = metadata.get("test_samples", "não informado")

    texto_comparacao = f"""### Comparação dos modelos

| Modelo | Acurácia | Precisão | Recall | F1-Score | ROC-AUC | Score |
|---|---:|---:|---:|---:|---:|---:|
{tabela}

O modelo selecionado pelo critério de score composto foi
**{melhor_modelo}**, com score de **{score}**.

O Recall do modelo vencedor foi **{recall}**, o F1-Score foi
**{f1}** e a ROC-AUC foi **{auc}**.

O conjunto de treinamento possui {treino} registros e o conjunto
de teste possui {teste} registros.
"""

    # Matrizes de confusão dos três modelos.
    matrizes = _get_confusion_records(context_data)

    if matrizes:
        linhas_matrizes = []

        for item in matrizes:
            linhas_matrizes.append(
                f"| {item['modelo']} | "
                f"{item['tn']:,} | "
                f"{item['fp']:,} | "
                f"{item['fn']:,} | "
                f"{item['tp']:,} |".replace(",", ".")
            )

        tabela_matrizes = "\n".join(linhas_matrizes)

        texto_erros = f"""### Análise das matrizes de confusão

As matrizes foram obtidas dos resultados persistidos dos três modelos
e representam as classificações realizadas no conjunto de teste.

| Modelo | Verdadeiros negativos (TN) | Falsos positivos (FP) | Falsos negativos (FN) | Verdadeiros positivos (TP) |
|---|---:|---:|---:|---:|
{tabela_matrizes}

**Interpretação dos resultados:**

- **Verdadeiros negativos (TN):** registros sem fatalidades classificados corretamente como negativos.
- **Falsos positivos (FP):** registros sem fatalidades classificados incorretamente como positivos.
- **Falsos negativos (FN):** registros com fatalidades classificados incorretamente como negativos.
- **Verdadeiros positivos (TP):** registros com fatalidades classificados corretamente como positivos.

O **Recall** representa a proporção de registros positivos reais
identificados corretamente. Portanto, uma quantidade menor de falsos
negativos, considerando o mesmo conjunto de teste, está associada
a uma identificação mais completa dos casos positivos.

O Random Forest apresentou {matrizes[-1]['fn']} falsos negativos e
{matrizes[-1]['tp']} verdadeiros positivos na matriz apresentada
para esse modelo. A comparação deve considerar também os falsos
positivos e as demais métricas de desempenho.

Falsos positivos também importam, pois representam registros
classificados como positivos sem pertencerem a essa classe.
"""

    else:
        texto_erros = """### Análise das matrizes de confusão

As matrizes de confusão não foram localizadas nos artefatos
fornecidos nesta consulta. Não é possível comparar os valores
de TN, FP, FN e TP sem esses dados.
"""

    texto_importancia = f"""### Importância das variáveis

O ranking de importância do Random Forest foi:

{importancia_texto}

Esses valores representam a contribuição relativa das variáveis
para as decisões do modelo. Não demonstram relações causais.

Também é importante observar que `total_on_board` é matematicamente
relacionada a `crew_on_board` e `passengers_on_board`, pois representa
a soma dessas quantidades. Portanto, suas importâncias não devem
ser interpretadas como contribuições totalmente independentes.
"""

    texto_limitacoes = """### Limitações metodológicas

O estudo realiza classificação retrospectiva de registros históricos.

Variáveis como fase do voo e local da queda podem ser documentadas
durante ou após o acidente. Assim, os resultados não representam
previsão de acidentes antes de sua ocorrência.

A importância das variáveis não comprova causalidade. Além disso,
os resultados dependem da qualidade, representatividade e
características da base histórica utilizada.

O modelo não deve ser empregado isoladamente em decisões
operacionais ou de segurança aeronáutica.
"""

    prompt_lower = prompt.lower()

    # 1. Resumo completo para o artigo científico.
    if (
        "artigo" in prompt_lower
        or "resultados e discussão" in prompt_lower
        or "resultados e discussao" in prompt_lower
    ):
        return (
            "## Resultados e Discussão\n\n"
            + texto_comparacao + "\n"
            + texto_erros + "\n"
            + texto_importancia + "\n"
            + texto_limitacoes
        )

    # 2. Análise exclusiva das variáveis.
    if any(
        termo in prompt_lower
        for termo in [
            "vari", "feature", "atributo",
            "importância", "importancia"
        ]
    ):
        return (
            "### Análise das Variáveis do Random Forest\n\n"
            + texto_importancia + "\n"
            + texto_limitacoes
        )

    # 3. Matrizes de confusão e métricas de erro.
    if any(
        termo in prompt_lower
        for termo in [
            "matriz", "falso negativo", "falso positivo",
            "recall", "erro", "confusão", "confusao"
        ]
    ):
        return (
            "### Análise das Matrizes de Confusão\n\n"
            + texto_erros
        )

    # 4. Comparação dos modelos.
    if any(
        termo in prompt_lower
        for termo in [
            "compar", "melhor modelo", "desempenho",
            "algoritmo", "três modelos", "tres modelos",
            "random forest", "regressão logística",
            "regressao logistica", "árvore de decisão",
            "arvore de decisao", "modelo vencedor",
            "modelo selecionado", "modelo escolhido",
            "por que", "porque", "qual modelo",
            "score", "acurácia", "acuracia",
            "precisão", "precisao", "f1", "roc-auc"
        ]
    ):
        return (
            "### Análise Comparativa dos Algoritmos\n\n"
            + texto_comparacao
        )

    # 5. Perguntas gerais.
    return (
        "### Assistente do PLANECRASH ANALYTICS\n\n"
        "Não identifiquei uma categoria específica para essa pergunta. "
        "Tente perguntar sobre comparação dos modelos, matrizes de "
        "confusão, Recall, importância das variáveis ou limitações "
        "metodológicas."
    )


def generate_paper_summary(
    results_dict: Dict[str, Any]
) -> str:
    """Gera a seção de Resultados e Discussão do artigo científico."""

    prompt = (
        "Redija uma seção acadêmica completa de Resultados e Discussão "
        "para o artigo PLANECRASH ANALYTICS.\n\n"
        "Compare Regressão Logística, Árvore de Decisão e Random Forest. "
        "Analise acurácia, precisão, Recall, F1-Score, ROC-AUC e score "
        "composto.\n\n"
        "Interprete as matrizes de confusão dos três modelos, incluindo "
        "verdadeiros negativos, falsos positivos, falsos negativos e "
        "verdadeiros positivos. Explique a importância do Recall e "
        "interprete a importância das variáveis do Random Forest.\n\n"
        "Explique a seleção do modelo pelo score composto e discuta "
        "as limitações metodológicas.\n\n"
        "Não invente valores, não estabeleça causalidade sem evidências "
        "e deixe explícito que o estudo é retrospectivo, não uma "
        "ferramenta de previsão operacional de acidentes."
    )

    resultado = query_llm(
        prompt=prompt,
        context_data=results_dict
    )

    return resultado.get("response", "")
