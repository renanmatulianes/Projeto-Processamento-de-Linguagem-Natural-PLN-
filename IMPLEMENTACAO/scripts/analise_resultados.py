# ################################################################
# PROJETO FINAL
#
# Universidade Federal de Sao Carlos (UFSCAR)
# Departamento de Computacao - Sorocaba (DComp-So)
# Disciplina: Processamento de Linguagem Natural
# Prof. Tiago A. Almeida
#
#
# Nome: João Augusto Luvizotto, Pedro Andrade Dorighello, Renan Matulianes Arnaldo
# RA: 823078, 824321, 824743
# ################################################################

# Arquivo com todas as funcoes e codigos referentes a analise dos resultados

"""Tabelas e figuras para analisar os resultados de validacao."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from .preprocessamento import CLASS_NAMES, VALID_CATEGORIES, clean_text


def classification_report_frame(y_true, y_pred) -> pd.DataFrame:
    """Transforma o classification_report em tabela."""

    report = classification_report(
        y_true,
        y_pred,
        labels=list(VALID_CATEGORIES),
        target_names=[CLASS_NAMES[label] for label in VALID_CATEGORIES],
        output_dict=True,
        zero_division=0,
    )
    return pd.DataFrame(report).T.round(4)


def confusion_matrix_frame(y_true, y_pred) -> pd.DataFrame:
    """Matriz de confusao com nomes curtos de classes."""

    labels = list(VALID_CATEGORIES)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    names = [f"{label} - {CLASS_NAMES[label]}" for label in labels]
    return pd.DataFrame(matrix, index=names, columns=names)


def plot_confusion_matrix(y_true, y_pred):
    """Plota matriz de confusao absoluta."""

    matrix = confusion_matrix(y_true, y_pred, labels=list(VALID_CATEGORIES))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    image = ax.imshow(matrix, cmap="YlGnBu")

    ax.set_title("Matriz de confusao da validacao")
    ax.set_xlabel("Predicao")
    ax.set_ylabel("Rotulo real")
    ax.set_xticks(range(len(VALID_CATEGORIES)), labels=[str(label) for label in VALID_CATEGORIES])
    ax.set_yticks(range(len(VALID_CATEGORIES)), labels=[str(label) for label in VALID_CATEGORIES])

    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            color = "white" if matrix[row, column] > threshold else "black"
            ax.text(column, row, str(matrix[row, column]), ha="center", va="center", color=color)

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_per_class_f1(report_df: pd.DataFrame):
    """Destaca o desempenho das classes minoritarias."""

    class_rows = [CLASS_NAMES[label] for label in VALID_CATEGORIES]
    scores = report_df.loc[class_rows, "f1-score"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar([str(label) for label in VALID_CATEGORIES], scores, color="#2563eb")
    ax.set_ylim(0, 1)
    ax.set_title("F1 por classe na validacao")
    ax.set_xlabel("Category")
    ax.set_ylabel("F1-score")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def error_examples(validation_frame: pd.DataFrame, y_pred, max_rows: int = 30) -> pd.DataFrame:
    """Retorna erros com trecho textual para leitura qualitativa."""

    errors = validation_frame[["Id", "Category", "Body"]].copy()
    errors["predicao"] = y_pred
    errors = errors.loc[errors["Category"].ne(errors["predicao"])].copy()
    errors["classe_real"] = errors["Category"].map(CLASS_NAMES)
    errors["classe_predita"] = errors["predicao"].map(CLASS_NAMES)
    errors["trecho_limpo"] = errors["Body"].map(clean_text).str.slice(0, 500)
    return errors.drop(columns="Body").head(max_rows)


def save_validation_artifacts(payload: dict[str, object], output_dir: str | Path) -> None:
    """Salva tabelas e figuras do melhor modelo no holdout."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    y_true = payload["y_true"]
    y_pred = payload["y_pred"]
    validation_frame = payload["validation_frame"]

    report = classification_report_frame(y_true, y_pred)
    report.to_csv(output_path / "classification_report.csv")
    confusion_matrix_frame(y_true, y_pred).to_csv(output_path / "matriz_confusao.csv")
    error_examples(validation_frame, y_pred).to_csv(output_path / "exemplos_erros.csv", index=False)

    confusion_fig = plot_confusion_matrix(y_true, y_pred)
    confusion_fig.savefig(output_path / "matriz_confusao.png", dpi=160)
    plt.close(confusion_fig)

    class_f1_fig = plot_per_class_f1(report)
    class_f1_fig.savefig(output_path / "f1_por_classe.png", dpi=160)
    plt.close(class_f1_fig)
