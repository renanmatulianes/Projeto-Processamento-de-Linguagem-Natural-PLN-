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

# Arquivo com todas as funcoes e codigos referentes a analise exploratoria

"""Analise exploratoria para a classificacao de pecas juridicas."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import pandas as pd

from .preprocessamento import CLASS_NAMES, VALID_CATEGORIES, clean_text, repair_mojibake, strip_accents, tokenize_text

_LEGAL_ENTITY_PATTERNS = {
    "citacoes_artigo": re.compile(r"\bartigo\b", flags=re.IGNORECASE),
    "citacoes_lei": re.compile(r"\blei\b", flags=re.IGNORECASE),
    "citacoes_sumula": re.compile(r"\bs[uú]mula\b", flags=re.IGNORECASE),
    "citacoes_constituicao": re.compile(r"\bconstitui[cç][aã]o\b|\bcf\b", flags=re.IGNORECASE),
    "referencias_stf": re.compile(r"\bstf\b|supremo tribunal federal", flags=re.IGNORECASE),
}
_LEGAL_ENTITY_PATTERNS["citacoes_sumula"] = re.compile(r"\bsumula\b", flags=re.IGNORECASE)
_LEGAL_ENTITY_PATTERNS["citacoes_constituicao"] = re.compile(r"\bconstituicao\b|\bcf\b", flags=re.IGNORECASE)


def load_datasets(train_path: str | Path, test_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Le os CSVs e valida as colunas minimas do desafio."""

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_expected = {"Id", "Body", "Category"}
    test_expected = {"Id", "Body"}
    if not train_expected.issubset(train_df.columns):
        raise ValueError(f"Colunas ausentes no treino: {sorted(train_expected - set(train_df.columns))}")
    if not test_expected.issubset(test_df.columns):
        raise ValueError(f"Colunas ausentes no teste: {sorted(test_expected - set(test_df.columns))}")

    return train_df, test_df


def dataset_overview(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Resume dimensoes, ausencias e duplicidade de IDs."""

    rows = []
    for split, frame in (("treino", train_df), ("teste", test_df)):
        rows.append(
            {
                "split": split,
                "linhas": len(frame),
                "colunas": len(frame.columns),
                "ids_duplicados": int(frame["Id"].duplicated().sum()),
                "textos_ausentes": int(frame["Body"].isna().sum()),
                "corpos_unicos": int(frame["Body"].nunique()),
                "corpos_duplicados": int(frame["Body"].duplicated().sum()),
            }
        )
    return pd.DataFrame(rows)


def class_distribution(train_df: pd.DataFrame) -> pd.DataFrame:
    """Conta classes validas e linhas fora da tarefa."""

    counts = train_df["Category"].value_counts(dropna=False).sort_index()
    rows = []
    for category, count in counts.items():
        category_int = int(category) if pd.notna(category) else category
        rows.append(
            {
                "Category": category_int,
                "classe": CLASS_NAMES.get(category_int, "Fora da tarefa"),
                "amostras": int(count),
                "proporcao": float(count / len(train_df)),
                "classe_valida": category_int in VALID_CATEGORIES,
            }
        )
    return pd.DataFrame(rows)


def encoding_summary(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Mostra a discrepancia de mojibake entre treino e teste."""

    rows = []
    for split, frame in (("treino", train_df), ("teste", test_df)):
        body = frame["Body"].astype(str)
        rows.append(
            {
                "split": split,
                "linhas_com_A_til_quebrado": int(body.str.contains("Ã", regex=False).sum()),
                "linhas_com_circunflexo_quebrado": int(body.str.contains("Â", regex=False).sum()),
            }
        )
    return pd.DataFrame(rows)


def document_lengths(train_df: pd.DataFrame) -> pd.DataFrame:
    """Calcula comprimento do texto limpo por documento."""

    lengths = train_df[["Id", "Category", "Body"]].copy()
    cleaned = lengths["Body"].map(clean_text)
    lengths["palavras"] = cleaned.str.split().map(len)
    lengths["caracteres"] = cleaned.str.len()
    return lengths.drop(columns="Body")


def length_summary(train_df: pd.DataFrame) -> pd.DataFrame:
    """Resume comprimentos por classe em uma tabela plana, própria para CSV."""

    lengths = document_lengths(train_df)
    summary = (
        lengths.groupby("Category", as_index=False)
        .agg(
            documentos=("Id", "size"),
            palavras_media=("palavras", "mean"),
            palavras_mediana=("palavras", "median"),
            palavras_desvio=("palavras", "std"),
            palavras_min=("palavras", "min"),
            palavras_max=("palavras", "max"),
            caracteres_media=("caracteres", "mean"),
            caracteres_mediana=("caracteres", "median"),
        )
        .sort_values("Category")
    )
    summary.insert(1, "classe", summary["Category"].map(CLASS_NAMES).fillna("Sem rotulo"))
    return summary.round(2)


def duplicate_summary(train_df: pd.DataFrame) -> pd.DataFrame:
    """Mede duplicatas e conflitos de rotulo entre textos repetidos."""

    labeled = train_df[train_df["Category"].isin(VALID_CATEGORIES)].copy()
    labeled["texto_limpo"] = labeled["Body"].map(clean_text)
    grouped_raw = labeled.groupby("Body")["Category"].agg(["size", "nunique"])
    grouped_clean = labeled.groupby("texto_limpo")["Category"].agg(["size", "nunique"])
    return pd.DataFrame(
        [
            {
                "linhas_rotuladas": len(labeled),
                "corpos_rotulados_unicos": int(labeled["Body"].nunique()),
                "linhas_rotuladas_duplicadas": int(labeled["Body"].duplicated().sum()),
                "grupos_duplicados_raw": int((grouped_raw["size"] > 1).sum()),
                "grupos_com_rotulos_conflitantes_raw": int((grouped_raw["nunique"] > 1).sum()),
                "linhas_em_grupos_conflitantes_raw": int(
                    grouped_raw.loc[grouped_raw["nunique"] > 1, "size"].sum()
                ),
                "textos_limpos_unicos": int(labeled["texto_limpo"].nunique()),
                "linhas_texto_limpo_duplicadas": int(labeled["texto_limpo"].duplicated().sum()),
                "grupos_duplicados_texto_limpo": int((grouped_clean["size"] > 1).sum()),
                "grupos_com_rotulos_conflitantes_texto_limpo": int((grouped_clean["nunique"] > 1).sum()),
                "linhas_em_grupos_conflitantes_texto_limpo": int(
                    grouped_clean.loc[grouped_clean["nunique"] > 1, "size"].sum()
                ),
            }
        ]
    )


def top_tokens_by_class(train_df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Lista tokens frequentes apos limpeza, tokenizacao e remocao de stop words."""

    rows = []
    labeled = train_df[train_df["Category"].isin(VALID_CATEGORIES)]
    for category, frame in labeled.groupby("Category"):
        counter: Counter[str] = Counter()
        for body in frame["Body"]:
            counter.update(tokenize_text(body, remove_stopwords=True, remove_accents=True))
        for token, frequency in counter.most_common(top_n):
            rows.append(
                {
                    "Category": int(category),
                    "classe": CLASS_NAMES[int(category)],
                    "token": token,
                    "frequencia": int(frequency),
                }
            )
    return pd.DataFrame(rows)


def encoding_quality_summary(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Compara sinais de codificacao quebrada antes e depois do reparo."""

    rows = []
    pattern = r"Ã|Â|�|â€"
    for split, frame in (("treino", train_df), ("teste", test_df)):
        body = frame["Body"].astype(str)
        repaired = body.map(repair_mojibake)
        before = int(body.str.contains(pattern, regex=True).sum())
        after = int(repaired.str.contains(pattern, regex=True).sum())
        rows.append(
            {
                "split": split,
                "linhas_com_sinais_antes": before,
                "linhas_com_sinais_depois": after,
                "reducao_percentual": round(100 * (1 - after / max(before, 1)), 2),
            }
        )
    return pd.DataFrame(rows)


def lexical_richness(train_df: pd.DataFrame) -> pd.DataFrame:
    """Calcula diversidade lexical aproximada por classe."""

    rows = []
    labeled = train_df[train_df["Category"].isin(VALID_CATEGORIES)]
    for category, frame in labeled.groupby("Category"):
        tokens: list[str] = []
        for body in frame["Body"]:
            tokens.extend(tokenize_text(body, remove_stopwords=True, remove_accents=True))
        unique_tokens = set(tokens)
        rows.append(
            {
                "Category": int(category),
                "classe": CLASS_NAMES[int(category)],
                "tokens": len(tokens),
                "vocabulario": len(unique_tokens),
                "diversidade_lexical": round(len(unique_tokens) / max(len(tokens), 1), 4),
            }
        )
    return pd.DataFrame(rows)


def legal_pattern_summary(train_df: pd.DataFrame) -> pd.DataFrame:
    """Extrai atributos simples de IE/NER juridico por expressoes regulares."""

    rows = []
    labeled = train_df[train_df["Category"].isin(VALID_CATEGORIES)]
    for category, frame in labeled.groupby("Category"):
        texts = frame["Body"].map(clean_text)
        row = {
            "Category": int(category),
            "classe": CLASS_NAMES[int(category)],
            "documentos": len(frame),
        }
        for name, pattern in _LEGAL_ENTITY_PATTERNS.items():
            counts = texts.map(lambda text, pattern=pattern: len(pattern.findall(strip_accents(text))))
            row[f"media_{name}"] = round(float(counts.mean()), 3)
            row[f"docs_com_{name}"] = int(counts.gt(0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def plot_class_distribution(train_df: pd.DataFrame):
    """Cria grafico de barras com o desbalanceamento das classes."""

    distribution = class_distribution(train_df)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#0f766e" if valid else "#b45309" for valid in distribution["classe_valida"]]
    ax.bar(distribution["Category"].astype(str), distribution["amostras"], color=colors)
    ax.set_title("Distribuicao das categorias no treino")
    ax.set_xlabel("Category")
    ax.set_ylabel("Numero de documentos")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_length_boxplot(train_df: pd.DataFrame):
    """Compara numero de palavras das cinco classes previstas."""

    lengths = document_lengths(train_df)
    categories = list(VALID_CATEGORIES)
    series = [lengths.loc[lengths["Category"].eq(category), "palavras"] for category in categories]

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    boxplot = ax.boxplot(
        series,
        tick_labels=[f"{category} - {CLASS_NAMES[category]}" for category in categories],
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#111827", "linewidth": 1.8},
    )
    colors = ["#0ea5e9", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6"]
    for box, color in zip(boxplot["boxes"], colors):
        box.set(facecolor=color, alpha=0.35)
    ax.set_title("Comprimento dos documentos por categoria")
    ax.set_xlabel("Classe")
    ax.set_ylabel("Palavras apos limpeza")
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", labelrotation=12)
    fig.tight_layout()
    return fig


def plot_length_histogram(train_df: pd.DataFrame):
    """Mostra um painel por classe, sem sobrepor distribuicoes desbalanceadas."""

    lengths = document_lengths(train_df)
    categories = list(VALID_CATEGORIES)
    colors = ["#0ea5e9", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)

    for ax, category, color in zip(axes.flat, categories, colors):
        values = lengths.loc[lengths["Category"].eq(category), "palavras"]
        median = float(values.median())
        ax.hist(values, bins=28, density=True, color=color, edgecolor="white", linewidth=0.5)
        ax.axvline(median, color="#111827", linestyle="--", linewidth=1.2, label=f"mediana: {median:.0f}")
        ax.set_title(f"{category} - {CLASS_NAMES[category]} (n={len(values)})", fontsize=10)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8, frameon=False)

    axes.flat[-1].axis("off")
    fig.suptitle("Distribuicao de tamanhos por classe", y=0.98)
    fig.text(0.5, 0.02, "Palavras apos limpeza", ha="center")
    fig.text(0.02, 0.5, "Densidade", va="center", rotation="vertical")
    fig.tight_layout(rect=(0.04, 0.05, 1, 0.95))
    return fig


def plot_top_tokens_by_class(train_df: pd.DataFrame, top_n: int = 8):
    """Plota os tokens mais frequentes em cada classe."""

    top_tokens = top_tokens_by_class(train_df, top_n=top_n)
    fig, axes = plt.subplots(len(VALID_CATEGORIES), 1, figsize=(9, 11), sharex=False)
    for ax, category in zip(axes, VALID_CATEGORIES):
        subset = top_tokens[top_tokens["Category"].eq(category)].sort_values("frequencia")
        ax.barh(subset["token"], subset["frequencia"], color="#0f766e")
        ax.set_title(f"{category} - {CLASS_NAMES[category]}", fontsize=10)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Tokens mais frequentes por classe apos limpeza e stop words", y=0.995)
    fig.tight_layout()
    return fig


def plot_lexical_richness(train_df: pd.DataFrame):
    """Compara vocabulario e diversidade lexical por classe."""

    richness = lexical_richness(train_df)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(richness["Category"].astype(str), richness["diversidade_lexical"], color="#7c3aed")
    ax.set_title("Diversidade lexical aproximada por classe")
    ax.set_xlabel("Category")
    ax.set_ylabel("vocabulario / tokens")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def save_eda_artifacts(train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: str | Path) -> None:
    """Salva tabelas e figuras usadas no relatorio/notebook."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    dataset_overview(train_df, test_df).to_csv(output_path / "resumo_bases.csv", index=False)
    class_distribution(train_df).to_csv(output_path / "distribuicao_classes.csv", index=False)
    encoding_summary(train_df, test_df).to_csv(output_path / "resumo_codificacao.csv", index=False)
    encoding_quality_summary(train_df, test_df).to_csv(output_path / "qualidade_codificacao.csv", index=False)
    length_summary(train_df).to_csv(output_path / "resumo_comprimentos.csv", index=False)
    duplicate_summary(train_df).to_csv(output_path / "resumo_duplicatas.csv", index=False)
    top_tokens_by_class(train_df).to_csv(output_path / "tokens_frequentes_por_classe.csv", index=False)
    lexical_richness(train_df).to_csv(output_path / "riqueza_lexical.csv", index=False)
    legal_pattern_summary(train_df).to_csv(output_path / "padroes_juridicos.csv", index=False)

    class_fig = plot_class_distribution(train_df)
    class_fig.savefig(output_path / "distribuicao_classes.png", dpi=160)
    plt.close(class_fig)

    length_fig = plot_length_boxplot(train_df)
    length_fig.savefig(output_path / "comprimento_por_classe.png", dpi=160)
    plt.close(length_fig)

    length_hist_fig = plot_length_histogram(train_df)
    length_hist_fig.savefig(output_path / "histograma_comprimentos.png", dpi=160)
    plt.close(length_hist_fig)

    top_tokens_fig = plot_top_tokens_by_class(train_df)
    top_tokens_fig.savefig(output_path / "tokens_frequentes_por_classe.png", dpi=160)
    plt.close(top_tokens_fig)

    lexical_fig = plot_lexical_richness(train_df)
    lexical_fig.savefig(output_path / "riqueza_lexical.png", dpi=160)
    plt.close(lexical_fig)
