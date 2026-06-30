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

"""Funcoes leves para montar tabelas e figuras do notebook principal."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .preprocessamento import CLASS_NAMES, clean_text, preprocess_model_text
from .analise_exploratoria import length_summary


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
EDA_DIR = OUTPUTS / "analise_exploratoria"
RESULTS_DIR = OUTPUTS / "analise_resultados"
FIG_DIR = OUTPUTS / "notebook_figs"

CLASS_LABELS = {
    0: "Acordao",
    1: "ARE",
    2: "Despacho",
    3: "RE",
    4: "Sentenca",
}


def carregar_dados() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega os arquivos originais de treino e teste."""

    return pd.read_csv(ROOT.parent / "train.csv"), pd.read_csv(ROOT.parent / "test.csv")


def mostrar_png(path: str | Path, width: int | None = None) -> None:
    """Exibe uma figura PNG salva em disco."""

    from IPython.display import Image, display

    display(Image(filename=str(path), width=width))


def mostrar_figuras(paths: list[str | Path], width: int | None = None) -> None:
    """Exibe uma lista de figuras existentes."""

    for path in paths:
        path = Path(path)
        if path.exists():
            mostrar_png(path, width=width)


def mostrar_figura(figura, width: int | None = None, dpi: int = 160) -> None:
    """Renderiza uma figura Matplotlib como PNG em notebooks com backend sem GUI."""

    from IPython.display import Image, display

    buffer = BytesIO()
    figura.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    display(Image(data=buffer.getvalue(), width=width))


def ler_json(path: str | Path) -> dict[str, Any]:
    """Le JSON UTF-8, retornando dicionario vazio quando ausente."""

    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def tabela_resumo_arquivos() -> pd.DataFrame:
    """Resume quais artefatos de resultado estao disponiveis."""

    grupos = [
        ("EDA", EDA_DIR),
        ("Resultados", RESULTS_DIR),
        ("Submissoes", OUTPUTS / "submissions"),
        ("Checkpoints", OUTPUTS),
    ]
    rows = []
    for nome, pasta in grupos:
        if not pasta.exists():
            rows.append({"grupo": nome, "arquivos": 0, "tamanho_mb": 0.0})
            continue
        arquivos = [p for p in pasta.rglob("*") if p.is_file()]
        rows.append(
            {
                "grupo": nome,
                "arquivos": len(arquivos),
                "tamanho_mb": round(sum(p.stat().st_size for p in arquivos) / 1_000_000, 2),
            }
        )
    return pd.DataFrame(rows)


def tabela_dados(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Resumo geral das bases."""

    labeled = train_df[train_df["Category"].isin(range(5))]
    return pd.DataFrame(
        [
            {"base": "treino total", "linhas": len(train_df), "colunas": train_df.shape[1]},
            {"base": "treino rotulado", "linhas": len(labeled), "colunas": labeled.shape[1]},
            {"base": "treino sem rotulo (-1)", "linhas": int((train_df["Category"] == -1).sum()), "colunas": train_df.shape[1]},
            {"base": "teste", "linhas": len(test_df), "colunas": test_df.shape[1]},
        ]
    )


def tabela_classes(train_df: pd.DataFrame) -> pd.DataFrame:
    """Distribuicao das classes de treino."""

    counts = train_df["Category"].value_counts().sort_index()
    total = int(counts.sum())
    rows = []
    for label, n in counts.items():
        label_int = int(label)
        nome = CLASS_LABELS.get(label_int, "Sem rotulo")
        rows.append(
            {
                "Category": label_int,
                "classe": nome,
                "n": int(n),
                "percentual": round(100 * int(n) / total, 2),
            }
        )
    return pd.DataFrame(rows)


def tabela_preprocessamento(train_df: pd.DataFrame, n: int = 4) -> pd.DataFrame:
    """Mostra exemplos antes/depois da limpeza principal."""

    sample = train_df.loc[train_df["Category"].isin(range(5)), ["Id", "Category", "Body"]].head(n).copy()
    sample["classe"] = sample["Category"].map(CLASS_LABELS)
    sample["texto_original"] = sample["Body"].astype(str).str.slice(0, 220)
    sample["texto_processado"] = sample["Body"].map(preprocess_model_text).str.slice(0, 220)
    return sample[["Id", "classe", "texto_original", "texto_processado"]]


def tabela_comprimentos(train_df: pd.DataFrame) -> pd.DataFrame:
    """Retorna o resumo plano de comprimento, pronto para exibicao no notebook."""

    columns = {
        "Category": "categoria",
        "classe": "classe",
        "documentos": "documentos",
        "palavras_media": "media de palavras",
        "palavras_mediana": "mediana de palavras",
        "palavras_desvio": "desvio de palavras",
        "palavras_min": "minimo de palavras",
        "palavras_max": "maximo de palavras",
        "caracteres_media": "media de caracteres",
        "caracteres_mediana": "mediana de caracteres",
    }
    return length_summary(train_df).rename(columns=columns)


def tabela_modelos_classicos() -> pd.DataFrame:
    """Resultados dos modelos rapidos salvos pelo pipeline."""

    path = OUTPUTS / "resultados_experimentos.csv"
    if not path.exists():
        path = OUTPUTS / "resultados_experimentos_completos.csv"
    df = pd.read_csv(path)
    cols = ["modelo", "f1_macro", "f1_weighted", "acuracia", "segundos_treino_validacao"]
    return df[cols].sort_values("f1_macro", ascending=False).round(4)


def tabela_plano_experimentos() -> pd.DataFrame:
    """Mapa dos grupos de modelos testados no projeto."""

    return pd.DataFrame(
        [
            {
                "grupo": "classico",
                "representacao": "TF-IDF palavras",
                "modelos": "ComplementNB, LinearSVC, LogisticRegression",
            },
            {
                "grupo": "classico + morfologia",
                "representacao": "TF-IDF apos stemming",
                "modelos": "LinearSVC",
            },
            {
                "grupo": "classico + caracteres",
                "representacao": "TF-IDF palavras + char n-grams",
                "modelos": "LinearSVC, SGD log-loss",
            },
            {
                "grupo": "denso",
                "representacao": "TF-IDF + TruncatedSVD",
                "modelos": "LogisticRegression",
            },
            {
                "grupo": "profundo",
                "representacao": "embeddings treinaveis",
                "modelos": "TextCNN, BiLSTM",
            },
            {
                "grupo": "transformer",
                "representacao": "subwords contextualizadas",
                "modelos": "BERTimbau, Legal-BERTimbau, XLM-RoBERTa",
            },
            {
                "grupo": "ensemble",
                "representacao": "media de logits + vies por classe",
                "modelos": "seeds, head-tail, 5-fold, blends diversos",
            },
            {
                "grupo": "pos-processamento",
                "representacao": "continuidade por Id",
                "modelos": "regra sequencial por vizinhos rotulados",
            },
        ]
    )


def tabela_resultados_completos() -> pd.DataFrame:
    """Tabela consolidada com todos os resultados locais registrados."""

    path = OUTPUTS / "resultados_experimentos_completos.csv"
    if path.exists():
        return pd.read_csv(path).sort_values("f1_macro", ascending=False).round(4)
    return tabela_modelos_classicos()


def tabela_relatorio_validacao() -> pd.DataFrame:
    """Relatorio por classe do melhor modelo/ensemble analisado localmente."""

    path = RESULTS_DIR / "classification_report_bertimbau_seed7_headtail.csv"
    if not path.exists():
        path = RESULTS_DIR / "classification_report.csv"
    df = pd.read_csv(path, index_col=0).round(4)
    return df


def tabela_matriz_confusao() -> pd.DataFrame:
    """Matriz de confusao do holdout local."""

    return pd.read_csv(RESULTS_DIR / "matriz_confusao.csv", index_col=0)


def tabela_transformers() -> pd.DataFrame:
    """Resume todos os experimentos pesados e blends registrados."""

    rows: list[dict[str, Any]] = []

    melhoria = ler_json(RESULTS_DIR / "resultado_melhoria_ensemble.json")
    if melhoria:
        rows.append(
            {
                "experimento": "BERTimbau 2 seeds calibrado",
                "tipo": "ensemble",
                "f1_macro_validacao": melhoria.get("f1_macro_ensemble_validacao"),
                "decisao": "mantido",
            }
        )

    headtail = ler_json(RESULTS_DIR / "resultado_melhoria_headtail_ensemble.json")
    if headtail:
        rows.append(
            {
                "experimento": "BERTimbau seed7 + head-tail",
                "tipo": "ensemble",
                "f1_macro_validacao": headtail.get("f1_macro"),
                "decisao": "mantido",
            }
        )

    fold = ler_json(RESULTS_DIR / "resultado_ensemble_com_5fold.json")
    if fold:
        best = fold.get("best", {})
        rows.append(
            {
                "experimento": "BERTimbau head-tail + 5-fold",
                "tipo": "ensemble/oof",
                "f1_macro_validacao": best.get("f1_macro"),
                "decisao": "mantido",
            }
        )

    legal = ler_json(RESULTS_DIR / "resultado_submission_legal_bertimbau_base_blend.json")
    if legal:
        rows.append(
            {
                "experimento": "Legal-BERTimbau blend",
                "tipo": "dominio juridico",
                "f1_macro_validacao": legal.get("validacao_blend_f1_macro"),
                "decisao": "mantido",
            }
        )

    seed13 = ler_json(RESULTS_DIR / "resultado_bertimbau_headtail_seed13_blend.json")
    if seed13:
        rows.append(
            {
                "experimento": "BERTimbau head-tail seed 13",
                "tipo": "seed diverso",
                "f1_macro_validacao": seed13.get("melhor_blend_grid", {}).get("f1_macro_calibrado"),
                "decisao": "ganho local pequeno",
            }
        )

    chunks = ler_json(RESULTS_DIR / "resultado_bertimbau_chunks256_seed7_blend.json")
    if chunks:
        rows.append(
            {
                "experimento": "BERTimbau chunks 256",
                "tipo": "texto longo",
                "f1_macro_validacao": chunks.get("melhor_geral", {}).get("f1_macro_calibrado"),
                "decisao": "nao priorizado",
            }
        )

    xlm = ler_json(RESULTS_DIR / "resultado_xlm_roberta_headtail.json")
    if xlm:
        rows.append(
            {
                "experimento": "XLM-RoBERTa head-tail",
                "tipo": "modelo multilingue",
                "f1_macro_validacao": xlm.get("xlm_roberta_head_tail", {}).get("f1_macro"),
                "decisao": xlm.get("recomendacao", "nao mantido"),
            }
        )

    lexical = ler_json(RESULTS_DIR / "resultado_modelo_diverso.json")
    if lexical:
        rows.append(
            {
                "experimento": "Blend lexical diverso",
                "tipo": "diversidade TF-IDF",
                "f1_macro_validacao": lexical.get("melhor_candidato", {}).get("f1_macro"),
                "decisao": "submetido",
            }
        )

    return pd.DataFrame(rows).round(4)


def tabela_pos_processamento() -> pd.DataFrame:
    """Resume a regra sequencial por Id e o numero de alteracoes."""

    seq = ler_json(RESULTS_DIR / "resultado_idseq_both_same_lexical.json")
    return pd.DataFrame(
        [
            {
                "etapa": "submissao anterior",
                "mudancas_vs_base": 0,
                "observacao": "blend BERTimbau + modelo lexical diverso",
            },
            {
                "etapa": "pos-processamento por Id",
                "mudancas_vs_base": seq.get("mudancas_vs_base", 123),
                "observacao": "vizinhos rotulados concordantes",
            },
        ]
    )


def tabela_are_re_binary_refiner() -> pd.DataFrame:
    """Resume o experimento do classificador binario ARE vs RE, se executado."""

    result_path = RESULTS_DIR / "resultado_are_re_binary_refiner.json"
    if not result_path.exists():
        return pd.DataFrame(
            [
                {
                    "status": "nao executado neste ambiente",
                    "detalhe": "rode run_are_re_binary_refiner.py para gerar o resumo",
                }
            ]
        )

    result = ler_json(result_path)
    best = result.get("melhor_validacao", {})
    return pd.DataFrame(
        [
            {
                "status": "executado",
                "modelo_binario": best.get("modelo_binario"),
                "baseline_validacao": result.get("baseline_validacao"),
                "baseline_f1_macro": best.get("baseline_f1_macro"),
                "f1_macro_refinado": best.get("f1_macro"),
                "delta_f1_macro": best.get("delta_f1_macro"),
                "trocas_validacao": best.get("trocas_validacao"),
                "gerou_submission": result.get("gerou_submission"),
                "mudancas_teste_vs_base": result.get("mudancas_teste_vs_base"),
            }
        ]
    )


def tabela_submissoes() -> pd.DataFrame:
    """Lista as submissoes mais relevantes."""

    rows = [
        ("bertimbau_seed7_headtail_plus_5fold_calibrado.csv", "melhor validacao antes do Legal-BERTimbau"),
        ("bertimbau_plus_legal_bertimbau_base.csv", "blend com modelo juridico"),
        ("bertimbau_plus_modelo_lexical_diverso.csv", "blend com diversidade lexical"),
        ("bertimbau_plus_modelo_lexical_diverso_idseq_both_same.csv", "versao com regra sequencial"),
    ]
    data = []
    for nome, papel in rows:
        path = OUTPUTS / "submissions" / nome
        if path.exists():
            df = pd.read_csv(path)
            data.append(
                {
                    "arquivo": nome,
                    "papel": papel,
                    "linhas": len(df),
                    "classes": ", ".join(map(str, sorted(df["Category"].unique()))),
                }
            )
    return pd.DataFrame(data)


def _save_barh(df: pd.DataFrame, x: str, y: str, title: str, path: Path, color: str = "#2f6fbb") -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, max(4, 0.45 * len(df))))
    plot_df = df.sort_values(x, ascending=True)
    ax.barh(plot_df[y], plot_df[x], color=color)
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.grid(axis="x", alpha=0.25)
    for i, value in enumerate(plot_df[x]):
        ax.text(value, i, f" {value:.4f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def gerar_figuras_notebook() -> None:
    """Gera figuras complementares usadas no notebook."""

    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    classicos = tabela_modelos_classicos()
    _save_barh(
        classicos,
        "f1_macro",
        "modelo",
        "Comparacao dos modelos classicos e densos",
        FIG_DIR / "modelos_classicos_f1.png",
    )

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.scatter(classicos["segundos_treino_validacao"], classicos["f1_macro"], s=70, color="#2f6fbb")
    for row in classicos.itertuples(index=False):
        ax.annotate(row.modelo.replace("tfidf_", ""), (row.segundos_treino_validacao, row.f1_macro), fontsize=8)
    ax.set_title("Custo de treino vs F1 macro")
    ax.set_xlabel("segundos no holdout")
    ax.set_ylabel("F1 macro")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "custo_vs_f1_classicos.png", dpi=160)
    plt.close(fig)

    transformers = tabela_transformers().dropna(subset=["f1_macro_validacao"])
    if not transformers.empty:
        _save_barh(
            transformers.rename(columns={"f1_macro_validacao": "f1_macro"}),
            "f1_macro",
            "experimento",
            "Experimentos pesados e blends",
            FIG_DIR / "experimentos_transformers_f1.png",
            color="#4f7f52",
        )

    milestones = pd.DataFrame(
        [
            {"marco": "TF-IDF morfologico", "f1": 0.8632, "fonte": "validacao"},
            {"marco": "BERTimbau 2 seeds", "f1": 0.9188, "fonte": "validacao"},
            {"marco": "Head-tail ensemble", "f1": 0.9271, "fonte": "validacao"},
            {"marco": "Head-tail + 5-fold", "f1": 0.9324, "fonte": "validacao"},
            {"marco": "Legal-BERTimbau blend", "f1": 0.9346, "fonte": "validacao"},
            {"marco": "Lexical diverso", "f1": 0.9294, "fonte": "validacao"},
            {"marco": "Id sequencial", "f1": 0.9346, "fonte": "validacao/analise"},
        ]
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = milestones["fonte"].map({"validacao": "#2f6fbb", "validacao/analise": "#b85c38"})
    ax.plot(milestones["marco"], milestones["f1"], color="#303030", linewidth=1.5)
    ax.scatter(milestones["marco"], milestones["f1"], s=80, c=colors)
    ax.set_title("Evolucao dos principais marcos")
    ax.set_ylabel("F1 macro / score publico")
    ax.set_ylim(0.84, 0.98)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "evolucao_marcos.png", dpi=160)
    plt.close(fig)

    audit_path = RESULTS_DIR / "idseq_both_same_lexical_audit.csv"
    if audit_path.exists():
        audit = pd.read_csv(audit_path)
        changes = audit.loc[audit["pred_original"] != audit["pred_final"]].copy()
        if not changes.empty:
            pivot = pd.crosstab(changes["pred_original"], changes["pred_final"])
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(pivot.values, cmap="YlGnBu")
            ax.set_title("Mudancas do pos-processamento por Id")
            ax.set_xlabel("classe final")
            ax.set_ylabel("classe original")
            ax.set_xticks(range(len(pivot.columns)), labels=[str(int(c)) for c in pivot.columns])
            ax.set_yticks(range(len(pivot.index)), labels=[str(int(c)) for c in pivot.index])
            for i in range(pivot.shape[0]):
                for j in range(pivot.shape[1]):
                    ax.text(j, i, str(int(pivot.values[i, j])), ha="center", va="center")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.tight_layout()
            fig.savefig(FIG_DIR / "mudancas_idseq.png", dpi=160)
            plt.close(fig)

    sub_path = OUTPUTS / "submissions" / "bertimbau_plus_modelo_lexical_diverso_idseq_both_same.csv"
    if sub_path.exists():
        sub = pd.read_csv(sub_path)
        counts = sub["Category"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.bar([CLASS_LABELS.get(int(i), str(i)) for i in counts.index], counts.values, color="#2f6fbb")
        ax.set_title("Distribuicao de classes na submissao final")
        ax.set_ylabel("quantidade")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "distribuicao_submissao_final.png", dpi=160)
        plt.close(fig)

    seq = pd.DataFrame(
        [
            {"etapa": "antes", "alteracoes": 0},
            {"etapa": "regra sequencial", "alteracoes": int(tabela_pos_processamento()["mudancas_vs_base"].max())},
        ]
    )
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.bar(seq["etapa"], seq["alteracoes"], color=["#8a8f98", "#b85c38"])
    ax.set_title("Alteracoes introduzidas pela regra sequencial")
    ax.set_ylabel("quantidade de predicoes alteradas")
    for i, value in enumerate(seq["alteracoes"]):
        ax.text(i, value + 2, f"{int(value)}", ha="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "impacto_regra_sequencial.png", dpi=160)
    plt.close(fig)


def tabela_erros_principais(n: int = 8) -> pd.DataFrame:
    """Mostra as maiores confusoes fora da diagonal."""

    matrix = tabela_matriz_confusao()
    rows = []
    for real in matrix.index:
        for pred in matrix.columns:
            if real == pred:
                continue
            valor = int(matrix.loc[real, pred])
            if valor:
                rows.append({"classe_real": real, "classe_predita": pred, "n": valor})
    return pd.DataFrame(rows).sort_values("n", ascending=False).head(n)


def exemplos_erros(n: int = 8) -> pd.DataFrame:
    """Carrega exemplos qualitativos de erro salvos pelo pipeline."""

    path = RESULTS_DIR / "exemplos_erros.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    cols = [c for c in ["Id", "classe_real", "classe_predita", "trecho_limpo"] if c in df.columns]
    return df[cols].head(n)


def diagnostico_sequencia_id(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Mede a continuidade de rotulos quando os exemplos sao ordenados por Id."""

    labeled = train_df[train_df["Category"].isin(range(5))].sort_values("Id")
    same = labeled["Category"].eq(labeled["Category"].shift())
    consecutive = labeled["Id"].diff().eq(1)
    counts = labeled["Category"].value_counts(normalize=True)
    chance = float((counts**2).sum())
    all_ids = set(train_df["Id"]) | set(test_df["Id"])
    return pd.DataFrame(
        [
            {
                "metrica": "Ids cobrem intervalo completo",
                "valor": len(all_ids) == max(all_ids) - min(all_ids) + 1,
            },
            {
                "metrica": "Pares rotulados consecutivos",
                "valor": int(consecutive.sum()),
            },
            {
                "metrica": "Mesma classe em pares consecutivos",
                "valor": round(float((same & consecutive).sum() / consecutive.sum()), 4),
            },
            {
                "metrica": "Mesma classe esperada ao acaso",
                "valor": round(chance, 4),
            },
        ]
    )
