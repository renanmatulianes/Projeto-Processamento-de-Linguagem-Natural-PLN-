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
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_context_window_lexical import (
    bodies_lookup,
    context_texts,
    estimator_scores,
    load_baseline_logits,
    merge_body_frames,
)
from scripts.experimentos import (
    diverse_candidate_builders,
    document_groups,
    grouped_holdout,
    labeled_subset,
)


ANALYSIS_DIR = Path("outputs/analise_resultados")
CACHE_DIR = ANALYSIS_DIR / "cache_logits"
SUBMISSION_DIR = Path("outputs/submissions")
CONTEXT_BIAS = np.asarray([0.25, -0.05, 0.55, 0.30, -0.25], dtype=np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("../train.csv"))
    parser.add_argument("--test", type=Path, default=Path("../test.csv"))
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--max-piece-chars", type=int, default=1200)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--gated-output", type=Path, default=SUBMISSION_DIR / "learned_sequence_refiner_gated.csv")
    parser.add_argument("--stacked-output", type=Path, default=SUBMISSION_DIR / "sequence_context_stacker.csv")
    parser.add_argument("--summary", type=Path, default=ANALYSIS_DIR / "resultado_sequence_calibration.json")
    return parser.parse_args()


def normalize_logits(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return values - values.mean(axis=1, keepdims=True)


def softmax(values: np.ndarray) -> np.ndarray:
    values = normalize_logits(values)
    exp_values = np.exp(values - values.max(axis=1, keepdims=True))
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    return {
        "f1_macro": float(f1_score(labels, predictions, average="macro")),
        "f1_weighted": float(f1_score(labels, predictions, average="weighted")),
        "accuracy": float(accuracy_score(labels, predictions)),
    }


def stack_features(*logit_blocks: np.ndarray) -> np.ndarray:
    normalized = [normalize_logits(block) for block in logit_blocks]
    probabilities = [softmax(block) for block in logit_blocks]
    margins = []
    for block in normalized:
        ordered = np.sort(block, axis=1)
        margins.append((ordered[:, -1] - ordered[:, -2])[:, None])
    return np.column_stack([*normalized, *probabilities, *margins]).astype(np.float32)


def make_stacker(c_value: float, class_weight: str | None):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=c_value,
            class_weight=class_weight,
            max_iter=2000,
            solver="lbfgs",
            random_state=42,
        ),
    )


def best_gate_threshold(
    labels: np.ndarray,
    baseline_logits: np.ndarray,
    learned_logits: np.ndarray,
) -> tuple[float, float, int]:
    baseline_pred = baseline_logits.argmax(axis=1)
    learned_pred = learned_logits.argmax(axis=1)
    changed = baseline_pred != learned_pred
    support = (
        learned_logits[np.arange(len(labels)), learned_pred]
        - learned_logits[np.arange(len(labels)), baseline_pred]
    )
    candidates = np.unique(support[changed])
    if not len(candidates):
        return float("inf"), float(f1_score(labels, baseline_pred, average="macro")), 0
    best = (-1.0, float(candidates[0]), 0)
    for threshold in candidates:
        predictions = baseline_pred.copy()
        apply = changed & (support >= threshold)
        predictions[apply] = learned_pred[apply]
        score = float(f1_score(labels, predictions, average="macro"))
        if score > best[0]:
            best = (score, float(threshold), int(apply.sum()))
    return best[1], best[0], best[2]


def apply_gate(
    baseline_logits: np.ndarray,
    learned_logits: np.ndarray,
    threshold: float,
) -> np.ndarray:
    baseline_pred = baseline_logits.argmax(axis=1)
    learned_pred = learned_logits.argmax(axis=1)
    support = (
        learned_logits[np.arange(len(learned_pred)), learned_pred]
        - learned_logits[np.arange(len(learned_pred)), baseline_pred]
    )
    predictions = baseline_pred.copy()
    apply = (baseline_pred != learned_pred) & (support >= threshold)
    predictions[apply] = learned_pred[apply]
    return predictions


def strict_context_logits(
    train_df: pd.DataFrame,
    labeled: pd.DataFrame,
    outer_train_idx: np.ndarray,
    outer_validation_idx: np.ndarray,
    radius: int,
    max_piece_chars: int,
) -> np.ndarray:
    cache_path = CACHE_DIR / f"context_window_r{radius}_strict_validation_logits.npy"
    if cache_path.exists():
        return np.load(cache_path)

    train_frame = labeled.iloc[outer_train_idx].reset_index(drop=True)
    validation_frame = labeled.iloc[outer_validation_idx].reset_index(drop=True)
    train_bodies = bodies_lookup(train_frame)
    validation_bodies = merge_body_frames(train_frame, validation_frame)
    x_train = context_texts(train_frame, train_bodies, radius, max_piece_chars)
    x_validation = context_texts(
        validation_frame, validation_bodies, radius, max_piece_chars
    )
    estimator = diverse_candidate_builders()["tfidf_caracteres_sgd_log"]()
    estimator.fit(x_train, train_frame["Category"].astype(int))
    logits = estimator_scores(estimator, x_validation)
    np.save(cache_path, logits)
    return logits


def main() -> None:
    args = parse_args()
    args.gated_output.parent.mkdir(parents=True, exist_ok=True)
    args.stacked_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    labeled = labeled_subset(train_df)
    outer_train_idx, outer_validation_idx = grouped_holdout(labeled, random_state=42)
    validation_frame = labeled.iloc[outer_validation_idx].reset_index(drop=True)
    labels = validation_frame["Category"].astype(int).to_numpy()
    groups = document_groups(validation_frame["Body"])

    baseline_validation = normalize_logits(load_baseline_logits("legal_blend", "validation"))
    baseline_test = normalize_logits(load_baseline_logits("legal_blend", "test"))
    learned_validation = normalize_logits(
        np.load(CACHE_DIR / "learned_sequence_refiner_validation_oof_logits.npy")
    )
    learned_test = normalize_logits(
        np.load(CACHE_DIR / "learned_sequence_refiner_test_logits.npy")
    )
    context_only_validation = strict_context_logits(
        train_df,
        labeled,
        outer_train_idx,
        outer_validation_idx,
        args.radius,
        args.max_piece_chars,
    )
    context_validation = normalize_logits(
        0.5 * baseline_validation + 0.5 * context_only_validation + CONTEXT_BIAS
    )
    context_only_test = np.load(
        CACHE_DIR / f"context_window_legal_blend_r{args.radius}_test_logits.npy"
    )
    context_test = normalize_logits(
        0.5 * baseline_test + 0.5 * context_only_test + CONTEXT_BIAS
    )

    splitter = StratifiedGroupKFold(
        n_splits=args.folds, shuffle=True, random_state=307
    )
    splits = list(splitter.split(validation_frame["Body"], labels, groups=groups))

    # Gate nested: o limiar aplicado em cada fold e escolhido sem seus rotulos.
    gated_oof = np.empty_like(labels)
    gate_rows = []
    gate_thresholds = []
    for fold, (train_idx, validation_idx) in enumerate(splits, start=1):
        threshold, train_f1, train_changes = best_gate_threshold(
            labels[train_idx],
            baseline_validation[train_idx],
            learned_validation[train_idx],
        )
        gate_thresholds.append(threshold)
        gated_oof[validation_idx] = apply_gate(
            baseline_validation[validation_idx],
            learned_validation[validation_idx],
            threshold,
        )
        gate_rows.append(
            {
                "fold": fold,
                "threshold": threshold,
                "train_f1_macro": train_f1,
                "train_changes": train_changes,
                "validation": metrics(labels[validation_idx], gated_oof[validation_idx]),
            }
        )
    final_gate_threshold = float(np.median(gate_thresholds))
    gated_test = apply_gate(baseline_test, learned_test, final_gate_threshold)

    # Stacker nested: C e balanceamento sao selecionados apenas nos folds
    # internos da porcao de treino de cada fold externo.
    features_validation = stack_features(
        baseline_validation, context_validation, learned_validation
    )
    features_test = stack_features(baseline_test, context_test, learned_test)
    c_values = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
    class_weights: list[str | None] = [None, "balanced"]
    stacked_oof = np.empty_like(labels)
    stack_rows = []
    selected_params: list[tuple[float, str | None]] = []
    for fold, (train_idx, validation_idx) in enumerate(splits, start=1):
        inner_groups = groups[train_idx]
        inner_splitter = StratifiedGroupKFold(
            n_splits=4, shuffle=True, random_state=500 + fold
        )
        inner_splits = list(
            inner_splitter.split(
                features_validation[train_idx],
                labels[train_idx],
                groups=inner_groups,
            )
        )
        best_score = -1.0
        best_params = (0.1, None)
        for c_value in c_values:
            for class_weight in class_weights:
                inner_oof = np.empty(len(train_idx), dtype=int)
                for inner_train, inner_validation in inner_splits:
                    model = make_stacker(c_value, class_weight)
                    model.fit(
                        features_validation[train_idx][inner_train],
                        labels[train_idx][inner_train],
                    )
                    inner_oof[inner_validation] = model.predict(
                        features_validation[train_idx][inner_validation]
                    )
                score = float(
                    f1_score(labels[train_idx], inner_oof, average="macro")
                )
                if score > best_score:
                    best_score = score
                    best_params = (c_value, class_weight)
        selected_params.append(best_params)
        model = make_stacker(*best_params)
        model.fit(features_validation[train_idx], labels[train_idx])
        stacked_oof[validation_idx] = model.predict(features_validation[validation_idx])
        stack_rows.append(
            {
                "fold": fold,
                "C": best_params[0],
                "class_weight": best_params[1],
                "inner_f1_macro": best_score,
                "validation": metrics(labels[validation_idx], stacked_oof[validation_idx]),
            }
        )

    final_params = Counter(selected_params).most_common(1)[0][0]
    final_stacker = make_stacker(*final_params)
    final_stacker.fit(features_validation, labels)
    stacked_test = final_stacker.predict(features_test).astype(int)

    pd.DataFrame({"Id": test_df["Id"].astype(int), "Category": gated_test}).to_csv(
        args.gated_output, index=False
    )
    pd.DataFrame({"Id": test_df["Id"].astype(int), "Category": stacked_test}).to_csv(
        args.stacked_output, index=False
    )

    baseline_pred = baseline_validation.argmax(axis=1)
    context_pred = context_validation.argmax(axis=1)
    learned_pred = learned_validation.argmax(axis=1)
    test_baseline_pred = baseline_test.argmax(axis=1)
    test_context_pred = context_test.argmax(axis=1)
    test_learned_pred = learned_test.argmax(axis=1)
    summary = {
        "usa_rotulos_vizinhos_na_inferencia": False,
        "validation": {
            "baseline": metrics(labels, baseline_pred),
            "context": metrics(labels, context_pred),
            "learned_sequence": metrics(labels, learned_pred),
            "gated_cross_fitted": metrics(labels, gated_oof),
            "stacked_cross_fitted": metrics(labels, stacked_oof),
        },
        "gate": {
            "folds": gate_rows,
            "final_threshold_median": final_gate_threshold,
            "test_changes_vs_baseline": int((gated_test != test_baseline_pred).sum()),
            "output": str(args.gated_output),
        },
        "stacker": {
            "folds": stack_rows,
            "final_C": final_params[0],
            "final_class_weight": final_params[1],
            "test_changes_vs_baseline": int((stacked_test != test_baseline_pred).sum()),
            "output": str(args.stacked_output),
        },
        "test_pairwise_differences": {
            "learned_vs_context": int((test_learned_pred != test_context_pred).sum()),
            "gated_vs_context": int((gated_test != test_context_pred).sum()),
            "stacked_vs_context": int((stacked_test != test_context_pred).sum()),
            "stacked_vs_learned": int((stacked_test != test_learned_pred).sum()),
        },
    }
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
