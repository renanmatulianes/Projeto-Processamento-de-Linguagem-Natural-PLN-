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
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_context_window_lexical import load_baseline_logits
from scripts.run_learned_sequence_refiner import normalize_logits
from scripts.experimentos import (
    document_groups,
    grouped_holdout,
    labeled_subset,
    predict_transformer_logits_ensemble,
    train_transformer_classifier,
)


ANALYSIS_DIR = Path("outputs/analise_resultados")
CACHE_DIR = ANALYSIS_DIR / "cache_logits"
CONTEXT_BIAS = np.asarray([0.25, -0.05, 0.55, 0.30, -0.25], dtype=np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("../train.csv"))
    parser.add_argument("--test", type=Path, default=Path("../test.csv"))
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=8e-6)
    parser.add_argument("--output", type=Path, default=Path("outputs/submissions/bertimbau_context_window.csv"))
    parser.add_argument("--summary", type=Path, default=ANALYSIS_DIR / "resultado_bertimbau_context_window.json")
    return parser.parse_args()


def text_lookup(frame: pd.DataFrame) -> dict[int, str]:
    unique = frame[["Id", "Body"]].drop_duplicates("Id")
    return dict(zip(unique["Id"].astype(int), unique["Body"].astype(str)))


def compact_context(item_id: int, own_body: str, bodies: dict[int, str]) -> str:
    pieces = []
    budgets = {-2: 140, -1: 220, 1: 220, 2: 140}
    for offset in [-2, -1]:
        value = bodies.get(item_id + offset)
        if value is not None:
            pieces.append(f"[PAGINA {offset}] {value[:budgets[offset]]}")
    own_body = str(own_body)
    head = own_body[:650]
    tail = own_body[-350:] if len(own_body) > 650 else ""
    pieces.append(f"[PAGINA ATUAL INICIO] {head}")
    if tail:
        pieces.append(f"[PAGINA ATUAL FIM] {tail}")
    for offset in [1, 2]:
        value = bodies.get(item_id + offset)
        if value is not None:
            pieces.append(f"[PAGINA +{offset}] {value[:budgets[offset]]}")
    return " [SEP] ".join(pieces)


def contextualized_labeled_frame(
    labeled: pd.DataFrame,
    outer_train_indices: np.ndarray,
    train_bodies: dict[int, str],
    inference_bodies: dict[int, str],
) -> pd.DataFrame:
    output = labeled.copy()
    train_positions = set(int(index) for index in outer_train_indices)
    contexts = []
    for position, row in output.iterrows():
        bodies = train_bodies if position in train_positions else inference_bodies
        contexts.append(compact_context(int(row["Id"]), str(row["Body"]), bodies))
    output["Body"] = contexts
    return output


def metrics(labels: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    predictions = logits.argmax(axis=1)
    return {
        "f1_macro": float(f1_score(labels, predictions, average="macro")),
        "f1_weighted": float(f1_score(labels, predictions, average="weighted")),
        "accuracy": float(accuracy_score(labels, predictions)),
    }


def lexical_context_logits(split: str) -> np.ndarray:
    legal = normalize_logits(load_baseline_logits("legal_blend", split))
    if split == "validation":
        context_only = np.load(CACHE_DIR / "context_window_r2_strict_validation_logits.npy")
    else:
        context_only = np.load(CACHE_DIR / "context_window_legal_blend_r2_test_logits.npy")
    return normalize_logits(0.5 * legal + 0.5 * context_only + CONTEXT_BIAS)


def select_blend_cross_fitted(
    frame: pd.DataFrame,
    labels: np.ndarray,
    bert_logits: np.ndarray,
) -> tuple[dict[str, object], np.ndarray]:
    bases = {
        "legal": normalize_logits(load_baseline_logits("legal_blend", "validation")),
        "lexical_context": lexical_context_logits("validation"),
        "learned_sequence": normalize_logits(
            np.load(CACHE_DIR / "learned_sequence_refiner_validation_oof_logits.npy")
        ),
    }
    candidates = {}
    for base_name, base_logits in bases.items():
        for weight in np.linspace(0.0, 1.0, 21):
            logits = (1.0 - weight) * base_logits + weight * bert_logits
            candidates[(base_name, float(weight))] = logits.argmax(axis=1)
    groups = document_groups(frame["Body"])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=607)
    splits = list(splitter.split(frame["Body"], labels, groups=groups))
    oof = np.empty_like(labels)
    selected = []
    rank_sums = Counter()
    fold_rows = []
    for fold, (selection_idx, heldout_idx) in enumerate(splits, start=1):
        ranked = sorted(
            candidates,
            key=lambda key: f1_score(
                labels[selection_idx], candidates[key][selection_idx], average="macro"
            ),
            reverse=True,
        )
        key = ranked[0]
        selected.append(key)
        oof[heldout_idx] = candidates[key][heldout_idx]
        fold_rows.append(
            {
                "fold": fold,
                "base": key[0],
                "bert_weight": key[1],
                "heldout_f1_macro": float(
                    f1_score(labels[heldout_idx], oof[heldout_idx], average="macro")
                ),
            }
        )
        for rank, candidate in enumerate(ranked):
            rank_sums[candidate] += rank
    final_key = min(rank_sums, key=rank_sums.get)
    return {
        "cross_fitted_metrics": {
            "f1_macro": float(f1_score(labels, oof, average="macro")),
            "f1_weighted": float(f1_score(labels, oof, average="weighted")),
            "accuracy": float(accuracy_score(labels, oof)),
        },
        "folds": fold_rows,
        "selected": [list(key) for key in selected],
        "final_base": final_key[0],
        "final_bert_weight": final_key[1],
    }, oof


def main() -> None:
    args = parse_args()
    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    labeled = labeled_subset(train_df)
    outer_train_idx, validation_idx = grouped_holdout(labeled, random_state=42)
    train_frame = labeled.iloc[outer_train_idx]
    train_bodies = text_lookup(train_frame)
    all_bodies = text_lookup(
        pd.concat([train_df[["Id", "Body"]], test_df[["Id", "Body"]]], ignore_index=True)
    )
    contextualized = contextualized_labeled_frame(
        labeled, outer_train_idx, train_bodies, all_bodies
    )

    validation_dir = Path("outputs/transformer_bertimbau_context_window_validacao")
    print("[bert-context] fine-tuning estrito")
    validation_payload = train_transformer_classifier(
        contextualized,
        model_name="outputs/transformer_bertimbau_head_tail_validacao/checkpoint-5500",
        output_dir=validation_dir,
        random_state=71,
        max_length=512,
        text_strategy="head",
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        train_indices=outer_train_idx,
        validation_indices=validation_idx,
        eval_steps=400,
        logging_steps=100,
        early_stopping_patience=2,
        fp16=True,
    )
    validation_logits = normalize_logits(validation_payload["validation_logits"])
    labels = labeled.iloc[validation_idx]["Category"].astype(int).to_numpy()
    standalone_metrics = metrics(labels, validation_logits)
    blend, _ = select_blend_cross_fitted(
        labeled.iloc[validation_idx].reset_index(drop=True), labels, validation_logits
    )
    np.save(CACHE_DIR / "bertimbau_context_window_validation_logits.npy", validation_logits)

    # Treino final: todos os rotulados; contexto de treino nao inclui textos do teste.
    full_train_bodies = text_lookup(labeled)
    final_contextualized = labeled.copy()
    final_contextualized["Body"] = [
        compact_context(int(row.Id), str(row.Body), full_train_bodies)
        for row in labeled.itertuples(index=False)
    ]
    final_dir = Path("outputs/transformer_bertimbau_context_window_final")
    print("[bert-context] fine-tuning final")
    final_payload = train_transformer_classifier(
        final_contextualized,
        model_name="outputs/transformer_bertimbau_head_tail_final/checkpoint-7656",
        output_dir=final_dir,
        random_state=71,
        max_length=512,
        text_strategy="head",
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        use_validation=False,
        logging_steps=100,
        fp16=True,
    )
    saved_model = final_dir / "final_model"
    final_payload["trainer"].save_model(saved_model)
    final_payload["tokenizer"].save_pretrained(saved_model)
    test_contexts = [
        compact_context(int(row.Id), str(row.Body), all_bodies)
        for row in test_df.itertuples(index=False)
    ]
    test_bert_logits = normalize_logits(
        predict_transformer_logits_ensemble(
            [saved_model], [1.0], test_contexts,
            max_length=512, text_strategy="head", batch_size=16,
        )
    )
    np.save(CACHE_DIR / "bertimbau_context_window_test_logits.npy", test_bert_logits)
    test_bases = {
        "legal": normalize_logits(load_baseline_logits("legal_blend", "test")),
        "lexical_context": lexical_context_logits("test"),
        "learned_sequence": normalize_logits(
            np.load(CACHE_DIR / "learned_sequence_refiner_test_logits.npy")
        ),
    }
    weight = float(blend["final_bert_weight"])
    final_logits = (1.0 - weight) * test_bases[blend["final_base"]] + weight * test_bert_logits
    predictions = final_logits.argmax(axis=1).astype(int)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Id": test_df["Id"].astype(int), "Category": predictions}).to_csv(
        args.output, index=False
    )
    summary = {
        "usa_rotulos_vizinhos_na_inferencia": False,
        "input": "texto compacto das paginas Id-2..Id+2",
        "standalone_validation": standalone_metrics,
        "blend_selection": blend,
        "best_validation_checkpoint": validation_payload["best_model_checkpoint"],
        "final_model": str(saved_model),
        "submission": str(args.output),
        "test_changes_vs_base": int(
            (predictions != test_bases[blend["final_base"]].argmax(axis=1)).sum()
        ),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
