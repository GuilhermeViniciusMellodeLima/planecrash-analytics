"""
Módulo de Avaliação e Métricas de Desempenho - PLANECRASH ANALYTICS

Calcula as métricas de desempenho dos modelos com dados reais de teste:
Acurácia, Precisão, Recall (Revocação), F1-Score, ROC-AUC e Matriz de Confusão.

A seleção do melhor modelo é realizada por meio de um score composto,
calculado como média aritmética ponderada das métricas Recall, F1-Score,
ROC-AUC e Precisão.

Autores:
  - Guilherme Vinicius Mello de Lima
  - Luiz Gustavo Alves dos Santos
"""

from typing import Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Calcula as métricas de classificação.

    A classe 1 (Acidente com vítimas fatais) é tratada
    como a classe positiva.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    # Matriz de Confusão: [[TN, FP], [FN, TP]]
    cm = confusion_matrix(y_true, y_pred)

    tn, fp, fn, tp = (
        int(cm[0, 0]),
        int(cm[0, 1]),
        int(cm[1, 0]),
        int(cm[1, 1])
    ) if cm.shape == (2, 2) else (0, 0, 0, 0)

    # Especificidade (Taxa de verdadeiros negativos)
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    # ROC-AUC e Curva ROC
    auc_val = 0.0
    fpr_list, tpr_list = [], []

    if y_prob is not None:
        try:
            auc_val = float(roc_auc_score(y_true, y_prob))

            fpr, tpr, _ = roc_curve(y_true, y_prob)

            fpr_list = fpr.tolist()
            tpr_list = tpr.tolist()

        except Exception:
            auc_val = 0.0

    return {
        "acuracia": round(acc, 4),
        "precisao": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc_val, 4),
        "especificidade": round(spec, 4),

        "matriz_confusao": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matriz": cm.tolist()
        },

        "curva_roc": {
            "fpr": fpr_list,
            "tpr": tpr_list
        }
    }


def compare_models(
    results_dict: Dict[str, Dict[str, Any]]
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Recebe os resultados dos modelos e gera:

    1. Tabela comparativa das métricas.
    2. Diagnóstico analítico do melhor modelo.

    A seleção do melhor modelo utiliza um score composto
    calculado por média aritmética ponderada:

        40% Recall
        30% F1-Score
        15% ROC-AUC
        15% Precisão

    O Recall recebe maior peso por priorizar a identificação
    de acidentes com vítimas fatais.
    """

    rows = []

    for model_name, res in results_dict.items():

        metrics = res.get("metrics", {})

        rows.append({
            "Modelo": model_name,
            "Acurácia": metrics.get("acuracia", 0.0),
            "Precisão": metrics.get("precisao", 0.0),
            "Recall": metrics.get("recall", 0.0),
            "F1-Score": metrics.get("f1_score", 0.0),
            "ROC-AUC": metrics.get("roc_auc", 0.0)
        })

    df_comp = pd.DataFrame(rows)

    # Seleção do melhor modelo pelo score composto
    best_model_name = None
    best_score = -1.0

    for _, row in df_comp.iterrows():

        # Média aritmética ponderada:
        # 40% Recall + 30% F1-Score + 15% ROC-AUC + 15% Precisão
        comp_score = (
            0.40 * row["Recall"]
            + 0.30 * row["F1-Score"]
            + 0.15 * row["ROC-AUC"]
            + 0.15 * row["Precisão"]
        )

        if comp_score > best_score:
            best_score = comp_score
            best_model_name = row["Modelo"]

    best_metrics = results_dict.get(
        best_model_name, {}
    ).get("metrics", {})

    best_cm = best_metrics.get("matriz_confusao", {})

    diagnosis = {
        "melhor_modelo": best_model_name,
        "score_composto": round(best_score, 4),

        "recall_vencedor": best_metrics.get("recall", 0.0),
        "f1_vencedor": best_metrics.get("f1_score", 0.0),
        "auc_vencedor": best_metrics.get("roc_auc", 0.0),

        "falsos_negativos": best_cm.get("fn", 0),
        "falsos_positivos": best_cm.get("fp", 0),

        "explicacao_tecnica": (
            f"O algoritmo '{best_model_name}' obteve o melhor "
            f"score composto segundo o critério de seleção adotado. "
            f"Alcançou um Recall de "
            f"{best_metrics.get('recall', 0.0):.2%}, "
            f"com {best_cm.get('fn', 0)} falsos negativos "
            f"(acidentes fatais classificados como sem vítimas), "
            f"F1-Score de "
            f"{best_metrics.get('f1_score', 0.0):.2%} "
            f"e ROC-AUC de "
            f"{best_metrics.get('roc_auc', 0.0):.2%}."
        )
    }

    return df_comp, diagnosis
