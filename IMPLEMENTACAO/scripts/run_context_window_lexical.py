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

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.experimentos import diverse_candidate_builders, grouped_holdout, labeled_subset
from scripts.preprocessamento import VALID_CATEGORIES


ANALYSIS_DIR = Path("outputs/analise_resultados")
CACHE_DIR = ANALYSIS_DIR / "cache_logits"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("../train.csv"))
    parser.add_argument("--test", type=Path, default=Path("../test.csv"))
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument("--max-piece-chars", type=int, default=1800)
    parser.add_argument(
        "--baseline",
        choices=["current", "legal_blend"],
        default="current",
        help="Logits de baseline usados no blend limpo.",
    )
    parser.add_argument(
        "--context-mode",
        choices=["strict", "transductive"],
        default="strict",
        help=(
            "strict: no holdout, contextos de treino usam apenas textos do split de treino; "
            "transductive: usa todos os textos disponiveis nos contextos."
        ),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["tfidf_caracteres_sgd_log"],
        help="Subconjunto de diverse_candidate_builders a avaliar.",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/submissions/context_window_clean_blend.csv"))
    parser.add_argument("--summary", type=Path, default=ANALYSIS_DIR / "resultado_context_window_lexical.json")
    parser.add_argument("--model-path", type=Path, default=Path("outputs/context_window_lexical.joblib"))
    parser.add_argument("--min-delta", type=float, default=0.0001)
    return parser.parse_args()


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def context_texts(
    frame: pd.DataFrame,
    bodies_by_id: dict[int, str],
    radius: int,
    max_piece_chars: int,
) -> pd.Series:
    contexts = []
    for item_id, body in zip(frame["Id"].astype(int), frame["Body"].astype(str)):
        pieces = []
        for offset in range(-radius, radius + 1):
            neighbor_id = int(item_id) + offset
            value = bodies_by_id.get(neighbor_id)
            if value is None:
                continue
            if max_piece_chars > 0:
                value = value[:max_piece_chars]
            marker = "PAGINA_ATUAL" if offset == 0 else ("PAGINA_ANTERIOR" if offset < 0 else "PAGINA_SEGUINTE")
            pieces.append(f"{marker}: {value}")
        if not pieces:
            if max_piece_chars > 0:
                body = body[:max_piece_chars]
            pieces.append(f"PAGINA_ATUAL: {body}")
        contexts.append("\n\n".join(pieces))
    return pd.Series(contexts, index=frame.index)


def bodies_lookup(frame: pd.DataFrame) -> dict[int, str]:
    """Cria dicionario Id -> Body sem duplicatas."""

    unique = frame[["Id", "Body"]].drop_duplicates("Id")
    return dict(zip(unique["Id"].astype(int), unique["Body"].astype(str)))


def merge_body_frames(*frames: pd.DataFrame) -> dict[int, str]:
    """Combina varias tabelas de textos em um dicionario Id -> Body."""

    merged = pd.concat([frame[["Id", "Body"]] for frame in frames], ignore_index=True)
    return bodies_lookup(merged)


def estimator_scores(estimator, texts: pd.Series) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        scores = np.log(np.clip(estimator.predict_proba(texts), 1e-8, 1.0))
    else:
        scores = estimator.decision_function(texts)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])

    classes = np.asarray(estimator.classes_, dtype=int)
    output = np.full((len(texts), len(VALID_CATEGORIES)), -20.0, dtype=np.float64)
    for source_col, label in enumerate(classes):
        if int(label) in VALID_CATEGORIES:
            output[:, int(label)] = scores[:, source_col]
    return output


def load_baseline_logits(kind: str, split: str) -> np.ndarray:
    """Carrega logits de baseline para validacao ou teste."""

    if kind == "current":
        return np.load(CACHE_DIR / f"current_{split}_logits.npy")

    if kind == "legal_blend":
        current = np.load(CACHE_DIR / f"current_{split}_logits.npy")
        if split == "validation":
            legal = np.load(CACHE_DIR / "legal_bertimbau_base_headtail_seed7_validation_logits.npy")
        elif split == "test":
            legal = np.load(CACHE_DIR / "legal_bertimbau_base_headtail_final_test_logits.npy")
        else:
            raise ValueError("split deve ser 'validation' ou 'test'.")
        bias = np.asarray([0.25, -0.05, 0.55, 0.3, -0.25], dtype=np.float64)
        return 0.77 * current + 0.23 * legal + bias

    raise ValueError(f"Baseline desconhecido: {kind}")


def search_blend(y_true: np.ndarray, baseline_logits: np.ndarray, context_logits: np.ndarray) -> dict[str, object]:
    baseline_pred = baseline_logits.argmax(axis=1)
    baseline_f1 = float(f1_score(y_true, baseline_pred, average="macro"))
    best = {
        "peso_contexto": 0.0,
        "bias": [0.0] * len(VALID_CATEGORIES),
        "f1_macro": baseline_f1,
        "f1_weighted": float(f1_score(y_true, baseline_pred, average="weighted")),
        "acuracia": float(accuracy_score(y_true, baseline_pred)),
        "baseline_f1_macro": baseline_f1,
    }
    candidate_biases = [
        np.zeros(len(VALID_CATEGORIES)),
        np.asarray([0.15, 0.2, 0.5, 0.0, -0.8], dtype=np.float64),
        np.asarray([0.65, -0.4, 0.0, -0.05, 0.25], dtype=np.float64),
        np.asarray([0.25, -0.05, 0.55, 0.3, -0.25], dtype=np.float64),
    ]
    for weight in np.linspace(0.0, 0.5, 51):
        for bias in candidate_biases:
            logits = (1.0 - weight) * baseline_logits + weight * context_logits + bias
            pred = logits.argmax(axis=1)
            f1_macro = float(f1_score(y_true, pred, average="macro"))
            if f1_macro > best["f1_macro"]:
                best = {
                    "peso_contexto": float(weight),
                    "bias": [float(x) for x in bias],
                    "f1_macro": f1_macro,
                    "f1_weighted": float(f1_score(y_true, pred, average="weighted")),
                    "acuracia": float(accuracy_score(y_true, pred)),
                    "baseline_f1_macro": baseline_f1,
                }
    best["delta_f1_macro"] = best["f1_macro"] - best["baseline_f1_macro"]
    return best


def main() -> None:
    args = parse_args()
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)

    labeled = labeled_subset(train_df)
    train_idx, validation_idx = grouped_holdout(labeled, random_state=42)
    train_frame = labeled.iloc[train_idx].reset_index(drop=True)
    validation_frame = labeled.iloc[validation_idx].reset_index(drop=True)

    if args.context_mode == "transductive":
        train_context_bodies = merge_body_frames(train_df, test_df)
        validation_context_bodies = train_context_bodies
        full_train_context_bodies = train_context_bodies
        test_context_bodies = train_context_bodies
    else:
        train_context_bodies = bodies_lookup(train_frame)
        validation_context_bodies = merge_body_frames(train_frame, validation_frame)
        full_train_context_bodies = bodies_lookup(labeled)
        test_context_bodies = merge_body_frames(labeled, test_df)

    x_train = context_texts(train_frame, train_context_bodies, args.radius, args.max_piece_chars)
    x_validation = context_texts(validation_frame, validation_context_bodies, args.radius, args.max_piece_chars)
    y_train = train_frame["Category"].astype(int)
    y_validation = validation_frame["Category"].astype(int).to_numpy()

    rows = []
    best_name = None
    best_estimator = None
    best_logits = None
    builders = diverse_candidate_builders()
    unknown_models = sorted(set(args.models) - set(builders))
    if unknown_models:
        raise ValueError(f"Modelos desconhecidos: {unknown_models}")
    for name in args.models:
        builder = builders[name]
        if name == "tfidf_palavras_caracteres_logreg":
            continue
        print(f"[context-window] treinando {name}")
        estimator = builder()
        estimator.fit(x_train, y_train)
        logits = estimator_scores(estimator, x_validation)
        pred = logits.argmax(axis=1)
        row = {
            "modelo": name,
            "f1_macro": float(f1_score(y_validation, pred, average="macro")),
            "f1_weighted": float(f1_score(y_validation, pred, average="weighted")),
            "acuracia": float(accuracy_score(y_validation, pred)),
        }
        rows.append(row)
        if best_estimator is None or row["f1_macro"] > max(item["f1_macro"] for item in rows[:-1]):
            best_name = name
            best_estimator = estimator
            best_logits = logits

    results = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    results.to_csv(ANALYSIS_DIR / "context_window_lexical_validacao.csv", index=False)

    baseline_logits = load_baseline_logits(args.baseline, "validation")
    best_blend = search_blend(y_validation, baseline_logits, best_logits)

    summary = {
        "baseline": args.baseline,
        "context_mode": args.context_mode,
        "radius": args.radius,
        "max_piece_chars": args.max_piece_chars,
        "resultados_validacao": results.to_dict(orient="records"),
        "melhor_modelo_contexto": best_name,
        "melhor_blend": best_blend,
        "gerou_submission": False,
    }

    if best_blend["delta_f1_macro"] >= args.min_delta:
        full_x = context_texts(labeled, full_train_context_bodies, args.radius, args.max_piece_chars)
        full_y = labeled["Category"].astype(int)
        final_estimator = diverse_candidate_builders()[best_name]()
        final_estimator.fit(full_x, full_y)
        joblib.dump(final_estimator, args.model_path)

        test_context = context_texts(test_df, test_context_bodies, args.radius, args.max_piece_chars)
        context_test_logits = estimator_scores(final_estimator, test_context)
        baseline_test_logits = load_baseline_logits(args.baseline, "test")
        final_logits = (
            (1.0 - best_blend["peso_contexto"]) * baseline_test_logits
            + best_blend["peso_contexto"] * context_test_logits
            + np.asarray(best_blend["bias"], dtype=np.float64)
        )
        submission = pd.DataFrame(
            {
                "Id": test_df["Id"].astype(int),
                "Category": final_logits.argmax(axis=1).astype(int),
            }
        )
        submission.to_csv(args.output, index=False)
        np.save(CACHE_DIR / f"context_window_{args.baseline}_r{args.radius}_test_logits.npy", context_test_logits)
        summary.update(
            {
                "gerou_submission": True,
                "submission": str(args.output),
                "model_path": str(args.model_path),
            }
        )

    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
