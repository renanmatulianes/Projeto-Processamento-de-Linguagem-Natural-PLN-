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
import copy
import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_context_window_lexical import estimator_scores, load_baseline_logits
from scripts.experimentos import (
    diverse_candidate_builders,
    document_groups,
    grouped_holdout,
    labeled_subset,
)


ANALYSIS_DIR = Path("outputs/analise_resultados")
CACHE_DIR = ANALYSIS_DIR / "cache_logits"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("../train.csv"))
    parser.add_argument("--test", type=Path, default=Path("../test.csv"))
    parser.add_argument("--radii", nargs="+", type=int, default=[2, 3, 5, 8])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--d-model", type=int, default=48)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("outputs/submissions/learned_sequence_refiner.csv"))
    parser.add_argument("--summary", type=Path, default=ANALYSIS_DIR / "resultado_learned_sequence_refiner.json")
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/learned_sequence_refiner"))
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_logits(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32)
    return logits - logits.mean(axis=1, keepdims=True)


def build_windows(
    target_ids: np.ndarray,
    logits_by_id: dict[int, np.ndarray],
    radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    width = 2 * radius + 1
    windows = np.zeros((len(target_ids), width, 5), dtype=np.float32)
    present = np.zeros((len(target_ids), width), dtype=np.bool_)
    for row, item_id in enumerate(target_ids.astype(int)):
        for col, offset in enumerate(range(-radius, radius + 1)):
            value = logits_by_id.get(int(item_id) + offset)
            if value is not None:
                windows[row, col] = value
                present[row, col] = True
    return windows, present


class SequenceResidualTransformer(nn.Module):
    def __init__(
        self,
        radius: int,
        d_model: int = 48,
        dropout: float = 0.15,
        input_dim: int = 5,
    ) -> None:
        super().__init__()
        self.radius = radius
        width = 2 * radius + 1
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.position = nn.Parameter(torch.zeros(1, width, d_model))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model + 5),
            nn.Linear(d_model + 5, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 5),
        )
        # O treinamento comeca exatamente no baseline e aprende apenas correcoes.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        windows: torch.Tensor,
        present: torch.Tensor,
        baseline_logits: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.input_projection(windows) + self.position
        hidden = self.encoder(hidden, src_key_padding_mask=~present)
        center = hidden[:, self.radius]
        residual = self.head(torch.cat([center, baseline_logits], dim=1))
        return baseline_logits + residual


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    windows: np.ndarray,
    present: np.ndarray,
    baseline: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    dataset = TensorDataset(
        torch.from_numpy(windows),
        torch.from_numpy(present),
        torch.from_numpy(baseline),
    )
    outputs: list[np.ndarray] = []
    for batch_windows, batch_present, batch_baseline in DataLoader(dataset, batch_size=batch_size):
        logits = model(
            batch_windows.to(device),
            batch_present.to(device),
            batch_baseline.to(device),
        )
        outputs.append(logits.cpu().numpy())
    return np.concatenate(outputs)


def metrics(labels: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    predictions = logits.argmax(axis=1)
    return {
        "f1_macro": float(f1_score(labels, predictions, average="macro")),
        "f1_weighted": float(f1_score(labels, predictions, average="weighted")),
        "accuracy": float(accuracy_score(labels, predictions)),
    }


def train_one(
    *,
    radius: int,
    seed: int,
    train_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    validation_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    epochs: int,
    patience: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    d_model: int,
    device: torch.device,
) -> tuple[SequenceResidualTransformer, dict[str, object]]:
    seed_everything(seed)
    train_windows, train_present, train_baseline, train_labels = train_arrays
    model = SequenceResidualTransformer(
        radius=radius,
        d_model=d_model,
        input_dim=int(train_windows.shape[2]),
    ).to(device)

    counts = np.bincount(train_labels, minlength=5).astype(np.float32)
    class_weights = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    class_weights /= class_weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights).to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    dataset = TensorDataset(
        torch.from_numpy(train_windows),
        torch.from_numpy(train_present),
        torch.from_numpy(train_baseline),
        torch.from_numpy(train_labels.astype(np.int64)),
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)

    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_metrics: dict[str, float] | None = None
    stale = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for windows, present, baseline, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(windows.to(device), present.to(device), baseline.to(device))
            loss = criterion(logits, labels.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        row: dict[str, float] = {"epoch": float(epoch), "loss": float(np.mean(losses))}
        if validation_arrays is not None:
            val_windows, val_present, val_baseline, val_labels = validation_arrays
            val_logits = predict_logits(
                model, val_windows, val_present, val_baseline, device, batch_size
            )
            val_metrics = metrics(val_labels, val_logits)
            row.update({f"val_{key}": value for key, value in val_metrics.items()})
            if best_metrics is None or val_metrics["f1_macro"] > best_metrics["f1_macro"] + 1e-6:
                best_metrics = val_metrics
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    history.append(row)
                    break
        else:
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        history.append(row)

    model.load_state_dict(best_state)
    result: dict[str, object] = {
        "radius": radius,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "history": history,
    }
    return model, result


def fit_lexical_features(
    train_frame: pd.DataFrame,
    feature_frame: pd.DataFrame,
    model_path: Path | None = None,
) -> tuple[object, np.ndarray]:
    estimator = diverse_candidate_builders()["tfidf_caracteres_sgd_log"]()
    estimator.fit(train_frame["Body"].astype(str), train_frame["Category"].astype(int))
    if model_path is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(estimator, model_path)
    logits = normalize_logits(estimator_scores(estimator, feature_frame["Body"].astype(str)))
    return estimator, logits


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[sequence] device={device}")
    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    labeled = labeled_subset(train_df)
    outer_train_idx, outer_validation_idx = grouped_holdout(labeled, random_state=42)
    outer_train = labeled.iloc[outer_train_idx].reset_index(drop=True)
    outer_validation = labeled.iloc[outer_validation_idx].reset_index(drop=True)

    # Features estritas: o lexical nunca ve os rotulos do holdout externo.
    strict_feature_frame = train_df[["Id", "Body"]].drop_duplicates("Id").reset_index(drop=True)
    print("[sequence] treinando emissor lexical estrito")
    _, strict_logits = fit_lexical_features(outer_train, strict_feature_frame)
    strict_logits_by_id = dict(
        zip(strict_feature_frame["Id"].astype(int), strict_logits, strict=True)
    )
    validation_baseline = normalize_logits(load_baseline_logits("legal_blend", "validation"))
    validation_labels = outer_validation["Category"].astype(int).to_numpy()
    validation_ids = outer_validation["Id"].astype(int).to_numpy()

    inner_train_idx, inner_validation_idx = grouped_holdout(
        outer_validation, random_state=137
    )
    baseline_metrics = metrics(validation_labels[inner_validation_idx], validation_baseline[inner_validation_idx])
    print(f"[sequence] baseline meta-validacao={baseline_metrics}")

    searches: list[dict[str, object]] = []
    trained: dict[tuple[int, int], SequenceResidualTransformer] = {}
    arrays_by_radius: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for radius in args.radii:
        windows, present = build_windows(validation_ids, strict_logits_by_id, radius)
        arrays_by_radius[radius] = (windows, present)
        for seed in args.seeds:
            print(f"[sequence] raio={radius} seed={seed}")
            model, result = train_one(
                radius=radius,
                seed=seed,
                train_arrays=(
                    windows[inner_train_idx],
                    present[inner_train_idx],
                    validation_baseline[inner_train_idx],
                    validation_labels[inner_train_idx],
                ),
                validation_arrays=(
                    windows[inner_validation_idx],
                    present[inner_validation_idx],
                    validation_baseline[inner_validation_idx],
                    validation_labels[inner_validation_idx],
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
            trained[(radius, seed)] = model
            print(f"[sequence] resultado={result['best_metrics']}")

    ranked = sorted(
        searches,
        key=lambda item: float((item["best_metrics"] or {}).get("f1_macro", -1.0)),
        reverse=True,
    )
    best = ranked[0]
    best_radius = int(best["radius"])
    best_epoch = int(best["best_epoch"])
    # Ensemble das seeds do melhor raio usando a epoca mediana observada.
    selected = [item for item in searches if int(item["radius"]) == best_radius]
    final_epochs = max(1, int(np.median([int(item["best_epoch"]) for item in selected])))
    print(
        f"[sequence] selecionado raio={best_radius}; melhor_epoca={best_epoch}; "
        f"epocas_finais={final_epochs}"
    )

    # Avalia ensemble de seeds no meta-holdout para uma estimativa mais estavel.
    selected_meta_logits = []
    windows, present = arrays_by_radius[best_radius]
    for item in selected:
        model = trained[(best_radius, int(item["seed"]))]
        selected_meta_logits.append(
            predict_logits(
                model,
                windows[inner_validation_idx],
                present[inner_validation_idx],
                validation_baseline[inner_validation_idx],
                device,
                args.batch_size,
            )
        )
    meta_ensemble_logits = np.mean(selected_meta_logits, axis=0)
    meta_ensemble_metrics = metrics(
        validation_labels[inner_validation_idx], meta_ensemble_logits
    )

    # Confirmacao mais robusta: OOF agrupado no holdout externo inteiro. Os
    # hiperparametros ja foram fixados acima; cada predicao abaixo vem de redes
    # que nao treinaram no respectivo fold nem em duplicatas do mesmo texto.
    cv_groups = document_groups(outer_validation["Body"])
    cv_splitter = StratifiedGroupKFold(
        n_splits=args.cv_folds, shuffle=True, random_state=211
    )
    cv_oof_logits = np.zeros_like(validation_baseline)
    cv_fold_rows: list[dict[str, object]] = []
    for fold, (cv_train_idx, cv_validation_idx) in enumerate(
        cv_splitter.split(outer_validation["Body"], validation_labels, groups=cv_groups),
        start=1,
    ):
        print(f"[sequence-cv] fold={fold}/{args.cv_folds}")
        fold_logits = []
        for seed in args.seeds:
            model, _ = train_one(
                radius=best_radius,
                seed=seed + 1000 * fold,
                train_arrays=(
                    windows[cv_train_idx],
                    present[cv_train_idx],
                    validation_baseline[cv_train_idx],
                    validation_labels[cv_train_idx],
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
            fold_logits.append(
                predict_logits(
                    model,
                    windows[cv_validation_idx],
                    present[cv_validation_idx],
                    validation_baseline[cv_validation_idx],
                    device,
                    args.batch_size,
                )
            )
        cv_oof_logits[cv_validation_idx] = np.mean(fold_logits, axis=0)
        cv_fold_rows.append(
            {
                "fold": fold,
                "n": int(len(cv_validation_idx)),
                "baseline": metrics(
                    validation_labels[cv_validation_idx],
                    validation_baseline[cv_validation_idx],
                ),
                "refiner": metrics(
                    validation_labels[cv_validation_idx],
                    cv_oof_logits[cv_validation_idx],
                ),
            }
        )
    cv_baseline_metrics = metrics(validation_labels, validation_baseline)
    cv_refiner_metrics = metrics(validation_labels, cv_oof_logits)
    np.save(CACHE_DIR / "learned_sequence_refiner_validation_oof_logits.npy", cv_oof_logits)
    print(
        f"[sequence-cv] baseline={cv_baseline_metrics}; "
        f"refiner={cv_refiner_metrics}"
    )

    # Emissor lexical final: treina somente nos rotulados e produz features de
    # todas as paginas. Os textos do teste entram apenas em predict/transform.
    full_feature_frame = (
        pd.concat(
            [train_df[["Id", "Body"]], test_df[["Id", "Body"]]],
            ignore_index=True,
        )
        .drop_duplicates("Id")
        .reset_index(drop=True)
    )
    print("[sequence] treinando emissor lexical final")
    _, full_logits = fit_lexical_features(
        labeled,
        full_feature_frame,
        args.model_dir / "lexical_emitter.joblib",
    )
    full_logits_by_id = dict(zip(full_feature_frame["Id"].astype(int), full_logits, strict=True))
    test_windows, test_present = build_windows(
        test_df["Id"].astype(int).to_numpy(), full_logits_by_id, best_radius
    )
    test_baseline = normalize_logits(load_baseline_logits("legal_blend", "test"))

    final_test_logits = []
    final_models = []
    for seed in args.seeds:
        print(f"[sequence] treino final seed={seed}")
        model, result = train_one(
            radius=best_radius,
            seed=seed,
            train_arrays=(windows, present, validation_baseline, validation_labels),
            validation_arrays=None,
            epochs=final_epochs,
            patience=final_epochs + 1,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            d_model=args.d_model,
            device=device,
        )
        model_path = args.model_dir / f"sequence_radius{best_radius}_seed{seed}.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "radius": best_radius,
                "d_model": args.d_model,
                "input_dim": int(windows.shape[2]),
                "seed": seed,
            },
            model_path,
        )
        final_models.append(str(model_path))
        final_test_logits.append(
            predict_logits(
                model,
                test_windows,
                test_present,
                test_baseline,
                device,
                args.batch_size,
            )
        )

    test_logits = np.mean(final_test_logits, axis=0)
    predictions = test_logits.argmax(axis=1).astype(int)
    submission = pd.DataFrame({"Id": test_df["Id"].astype(int), "Category": predictions})
    submission.to_csv(args.output, index=False)
    np.save(CACHE_DIR / "learned_sequence_refiner_test_logits.npy", test_logits)

    baseline_test_pred = test_baseline.argmax(axis=1)
    summary = {
        "metodo": "Transformer residual sobre logits textuais de paginas vizinhas",
        "usa_rotulos_vizinhos_na_inferencia": False,
        "device": str(device),
        "outer_holdout_size": int(len(outer_validation)),
        "meta_train_size": int(len(inner_train_idx)),
        "meta_validation_size": int(len(inner_validation_idx)),
        "meta_validation_baseline": baseline_metrics,
        "busca": searches,
        "best_radius": best_radius,
        "final_epochs": final_epochs,
        "meta_validation_ensemble": meta_ensemble_metrics,
        "delta_f1_macro_meta": float(
            meta_ensemble_metrics["f1_macro"] - baseline_metrics["f1_macro"]
        ),
        "cross_validation": {
            "n_splits": args.cv_folds,
            "folds": cv_fold_rows,
            "baseline": cv_baseline_metrics,
            "refiner": cv_refiner_metrics,
            "delta_f1_macro": float(
                cv_refiner_metrics["f1_macro"] - cv_baseline_metrics["f1_macro"]
            ),
        },
        "submission": str(args.output),
        "mudancas_teste_vs_legal_blend": int((predictions != baseline_test_pred).sum()),
        "modelos": final_models,
        "emissor_lexical": str(args.model_dir / "lexical_emitter.joblib"),
    }
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "busca"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
