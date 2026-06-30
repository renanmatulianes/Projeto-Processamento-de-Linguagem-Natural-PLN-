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

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_context_window_lexical import load_baseline_logits
from scripts.run_learned_sequence_refiner import (
    build_windows,
    metrics,
    normalize_logits,
    predict_logits,
    train_one,
)
from scripts.experimentos import document_groups, grouped_holdout, labeled_subset


ANALYSIS_DIR = Path("outputs/analise_resultados")
CACHE_DIR = ANALYSIS_DIR / "cache_logits"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("../train.csv"))
    parser.add_argument("--test", type=Path, default=Path("../test.csv"))
    parser.add_argument("--radii", nargs="+", type=int, default=[1, 2, 3, 5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--d-model", type=int, default=48)
    parser.add_argument("--output", type=Path, default=Path("outputs/submissions/bert_neighbor_oof_sequence_refiner.csv"))
    parser.add_argument("--summary", type=Path, default=ANALYSIS_DIR / "resultado_bert_neighbor_oof_sequence_refiner.json")
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/bert_neighbor_oof_sequence_refiner"))
    return parser.parse_args()


def load_feature_map(path: Path) -> dict[int, np.ndarray]:
    payload = np.load(path)
    logits = normalize_logits(payload["logits"])
    return dict(zip(payload["ids"].astype(int), logits, strict=True))


def replace_labeled_with_oof(feature_map: dict[int, np.ndarray]) -> int:
    """Evita que logits in-sample funcionem como proxy dos rotulos vizinhos."""

    oof = pd.read_csv(
        "outputs/transformer_bertimbau_head_tail_5fold_run/oof_predictions.csv"
    )
    columns = [f"logit_{label}" for label in range(5)]
    logits = normalize_logits(oof[columns].to_numpy(dtype=np.float32))
    for item_id, values in zip(oof["Id"].astype(int), logits, strict=True):
        feature_map[int(item_id)] = values
    return int(len(oof))


def train_model(args: argparse.Namespace) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    labeled = labeled_subset(train_df)
    _, validation_idx = grouped_holdout(labeled, random_state=42)
    validation_frame = labeled.iloc[validation_idx].reset_index(drop=True)
    labels = validation_frame["Category"].astype(int).to_numpy()
    ids = validation_frame["Id"].astype(int).to_numpy()
    baseline = normalize_logits(load_baseline_logits("legal_blend", "validation"))
    strict_features = load_feature_map(CACHE_DIR / "neighbor_bert_headtail_strict_train.npz")
    final_features = load_feature_map(CACHE_DIR / "neighbor_bert_headtail_final_all.npz")
    replaced_strict = replace_labeled_with_oof(strict_features)
    replaced_final = replace_labeled_with_oof(final_features)
    print(
        f"[bert-neighbor] emissoes OOF substituidas: "
        f"strict={replaced_strict}, final={replaced_final}"
    )

    inner_train_idx, inner_validation_idx = grouped_holdout(
        validation_frame, random_state=137
    )
    searches = []
    arrays_by_radius = {}
    for radius in args.radii:
        windows, present = build_windows(ids, strict_features, radius)
        arrays_by_radius[radius] = (windows, present)
        for seed in args.seeds:
            print(f"[bert-neighbor] raio={radius} seed={seed}")
            _, result = train_one(
                radius=radius,
                seed=seed,
                train_arrays=(
                    windows[inner_train_idx], present[inner_train_idx],
                    baseline[inner_train_idx], labels[inner_train_idx],
                ),
                validation_arrays=(
                    windows[inner_validation_idx], present[inner_validation_idx],
                    baseline[inner_validation_idx], labels[inner_validation_idx],
                ),
                epochs=args.epochs,
                patience=args.patience,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                d_model=args.d_model,
                device=device,
            )
            searches.append(result)
            print(result["best_metrics"])

    best = max(searches, key=lambda row: row["best_metrics"]["f1_macro"])
    best_radius = int(best["radius"])
    selected = [row for row in searches if int(row["radius"]) == best_radius]
    final_epochs = max(1, int(np.median([int(row["best_epoch"]) for row in selected])))
    windows, present = arrays_by_radius[best_radius]

    # OOF agrupado para comparacao justa com os demais candidatos.
    groups = document_groups(validation_frame["Body"])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=211)
    oof_logits = np.zeros_like(baseline)
    fold_rows = []
    for fold, (train_idx, fold_validation_idx) in enumerate(
        splitter.split(validation_frame["Body"], labels, groups=groups), start=1
    ):
        fold_predictions = []
        for seed in args.seeds:
            model, _ = train_one(
                radius=best_radius,
                seed=seed + 1000 * fold,
                train_arrays=(
                    windows[train_idx], present[train_idx],
                    baseline[train_idx], labels[train_idx],
                ),
                validation_arrays=None,
                epochs=final_epochs,
                patience=final_epochs + 1,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                d_model=args.d_model,
                device=device,
            )
            fold_predictions.append(
                predict_logits(
                    model, windows[fold_validation_idx], present[fold_validation_idx],
                    baseline[fold_validation_idx], device, args.batch_size,
                )
            )
        oof_logits[fold_validation_idx] = np.mean(fold_predictions, axis=0)
        fold_rows.append(
            {
                "fold": fold,
                "n": int(len(fold_validation_idx)),
                "metrics": metrics(labels[fold_validation_idx], oof_logits[fold_validation_idx]),
            }
        )
    oof_metrics = metrics(labels, oof_logits)
    np.save(CACHE_DIR / "bert_neighbor_sequence_validation_oof_logits.npy", oof_logits)

    # Treino final e inferencia.
    test_windows, test_present = build_windows(
        test_df["Id"].astype(int).to_numpy(), final_features, best_radius
    )
    test_baseline = normalize_logits(load_baseline_logits("legal_blend", "test"))
    args.model_dir.mkdir(parents=True, exist_ok=True)
    final_logits = []
    model_paths = []
    for seed in args.seeds:
        model, _ = train_one(
            radius=best_radius,
            seed=seed,
            train_arrays=(windows, present, baseline, labels),
            validation_arrays=None,
            epochs=final_epochs,
            patience=final_epochs + 1,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            d_model=args.d_model,
            device=device,
        )
        model_path = args.model_dir / f"radius{best_radius}_seed{seed}.pt"
        torch.save(
            {
                "state_dict": model.state_dict(), "radius": best_radius,
                "d_model": args.d_model, "input_dim": 5, "seed": seed,
            },
            model_path,
        )
        model_paths.append(str(model_path))
        final_logits.append(
            predict_logits(
                model, test_windows, test_present, test_baseline,
                device, args.batch_size,
            )
        )
    test_logits = np.mean(final_logits, axis=0)
    predictions = test_logits.argmax(axis=1).astype(int)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Id": test_df["Id"].astype(int), "Category": predictions}).to_csv(
        args.output, index=False
    )
    np.save(CACHE_DIR / "bert_neighbor_sequence_test_logits.npy", test_logits)
    return {
        "usa_rotulos_vizinhos_na_inferencia": False,
        "neighbor_features": "BERTimbau head-tail logits; rotulados sempre OOF",
        "labeled_neighbor_logits_oof": True,
        "best_radius": best_radius,
        "final_epochs": final_epochs,
        "searches": searches,
        "cross_validation": {
            "folds": fold_rows,
            "baseline": metrics(labels, baseline),
            "refiner": oof_metrics,
            "delta_f1_macro": oof_metrics["f1_macro"] - metrics(labels, baseline)["f1_macro"],
        },
        "submission": str(args.output),
        "changes_vs_baseline": int((predictions != test_baseline.argmax(axis=1)).sum()),
        "models": model_paths,
    }


def main() -> None:
    args = parse_args()
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary = train_model(args)
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "searches"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
