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

# Arquivo com todas as funcoes e codigos referentes aos experimentos

"""Experimentos supervisionados e treino final do classificador."""

from __future__ import annotations

import hashlib
import inspect
import gc
import json
import math
import os
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

from .preprocessamento import VALID_CATEGORIES, clean_text, preprocess_model_text, preprocess_stemmed_text, tokenize_text

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def labeled_subset(train_df: pd.DataFrame) -> pd.DataFrame:
    """Mantem apenas rotulos previstos na submissao."""

    subset = train_df.loc[train_df["Category"].isin(VALID_CATEGORIES), ["Id", "Body", "Category"]].copy()
    subset["Category"] = subset["Category"].astype(int)
    return subset.reset_index(drop=True)


def document_groups(texts: pd.Series) -> np.ndarray:
    """Agrupa textos iguais apos limpeza para reduzir vazamento na validacao."""

    hashes = []
    for text in texts:
        cleaned = preprocess_model_text(text)
        hashes.append(hashlib.sha1(cleaned.encode("utf-8")).hexdigest())
    return np.asarray(hashes)


def _word_vectorizer(*, preprocessor: Callable[[object], str] = preprocess_model_text) -> TfidfVectorizer:
    return TfidfVectorizer(
        preprocessor=preprocessor,
        strip_accents="unicode",
        lowercase=True,
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        max_features=150_000,
        sublinear_tf=True,
        dtype=np.float32,
    )


def _char_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        preprocessor=preprocess_model_text,
        strip_accents="unicode",
        lowercase=True,
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=120_000,
        sublinear_tf=True,
        dtype=np.float32,
    )


def _linear_svc() -> LinearSVC:
    return LinearSVC(C=1.2, class_weight="balanced", random_state=42)


def _logistic_regression() -> LogisticRegression:
    return LogisticRegression(
        C=2.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
        solver="saga",
    )


def candidate_builders() -> dict[str, Callable[[], Pipeline]]:
    """Define modelos comparaveis com TF-IDF de palavras e caracteres."""

    return {
        "tfidf_palavras_complement_nb": lambda: Pipeline(
            [
                ("tfidf", _word_vectorizer()),
                ("modelo", ComplementNB(alpha=0.5)),
            ]
        ),
        "tfidf_palavras_linear_svc": lambda: Pipeline(
            [
                ("tfidf", _word_vectorizer()),
                ("modelo", _linear_svc()),
            ]
        ),
        "tfidf_palavras_logreg": lambda: Pipeline(
            [
                ("tfidf", _word_vectorizer()),
                ("modelo", _logistic_regression()),
            ]
        ),
        "tfidf_morfologico_linear_svc": lambda: Pipeline(
            [
                ("tfidf", _word_vectorizer(preprocessor=preprocess_stemmed_text)),
                ("modelo", _linear_svc()),
            ]
        ),
        "tfidf_svd_denso_logreg": lambda: Pipeline(
            [
                ("tfidf", _word_vectorizer()),
                ("svd", TruncatedSVD(n_components=300, random_state=42)),
                ("normalizacao", Normalizer(copy=False)),
                ("modelo", _logistic_regression()),
            ]
        ),
        "tfidf_palavras_caracteres_linear_svc": lambda: Pipeline(
            [
                (
                    "tfidf",
                    FeatureUnion(
                        [
                            ("palavras", _word_vectorizer()),
                            ("caracteres", _char_vectorizer()),
                        ]
                    ),
                ),
                ("modelo", _linear_svc()),
            ]
        ),
    }


def diverse_candidate_builders() -> dict[str, Callable[[], Pipeline]]:
    """Modelos lexicais probabilisticos usados para diversificar ensembles fortes."""

    return {
        "tfidf_palavras_caracteres_sgd_log": lambda: Pipeline(
            [
                (
                    "tfidf",
                    FeatureUnion(
                        [
                            ("palavras", _word_vectorizer()),
                            ("caracteres", _char_vectorizer()),
                        ]
                    ),
                ),
                (
                    "modelo",
                    SGDClassifier(
                        loss="log_loss",
                        alpha=1e-5,
                        penalty="elasticnet",
                        l1_ratio=0.05,
                        class_weight="balanced",
                        max_iter=50,
                        tol=1e-4,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "tfidf_caracteres_sgd_log": lambda: Pipeline(
            [
                ("tfidf", _char_vectorizer()),
                (
                    "modelo",
                    SGDClassifier(
                        loss="log_loss",
                        alpha=1e-5,
                        penalty="l2",
                        class_weight="balanced",
                        max_iter=60,
                        tol=1e-4,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "tfidf_palavras_morfologia_caracteres_sgd_log": lambda: Pipeline(
            [
                (
                    "tfidf",
                    FeatureUnion(
                        [
                            ("palavras", _word_vectorizer()),
                            ("morfologia", _word_vectorizer(preprocessor=preprocess_stemmed_text)),
                            ("caracteres", _char_vectorizer()),
                        ]
                    ),
                ),
                (
                    "modelo",
                    SGDClassifier(
                        loss="log_loss",
                        alpha=7e-6,
                        penalty="elasticnet",
                        l1_ratio=0.03,
                        class_weight="balanced",
                        max_iter=60,
                        tol=1e-4,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "tfidf_palavras_caracteres_logreg": lambda: Pipeline(
            [
                (
                    "tfidf",
                    FeatureUnion(
                        [
                            ("palavras", _word_vectorizer()),
                            ("caracteres", _char_vectorizer()),
                        ]
                    ),
                ),
                (
                    "modelo",
                    LogisticRegression(
                        C=3.0,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=42,
                        solver="saga",
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def grouped_holdout(
    labeled_df: pd.DataFrame,
    *,
    random_state: int = 42,
    n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Separa validacao estratificada sem espalhar duplicatas entre folds."""

    groups = document_groups(labeled_df["Body"])
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, validation_idx = next(
        splitter.split(labeled_df["Body"], labeled_df["Category"], groups=groups)
    )
    return train_idx, validation_idx


def evaluate_candidates(
    train_df: pd.DataFrame,
    *,
    random_state: int = 42,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Compara candidatos em um holdout por grupos e devolve o melhor."""

    labeled = labeled_subset(train_df)
    train_idx, validation_idx = grouped_holdout(labeled, random_state=random_state)
    x_train = labeled.loc[train_idx, "Body"]
    y_train = labeled.loc[train_idx, "Category"]
    x_validation = labeled.loc[validation_idx, "Body"]
    y_validation = labeled.loc[validation_idx, "Category"]

    rows = []
    best_payload: dict[str, object] | None = None
    builders = candidate_builders()

    try:
        from tqdm.auto import tqdm

        candidates = tqdm(
            builders.items(),
            total=len(builders),
            desc="modelos classicos",
            disable=not show_progress,
        )
    except ImportError:  # pragma: no cover - dependencia ja listada em requirements.
        candidates = builders.items()

    for name, builder in candidates:
        start = time.perf_counter()
        estimator = builder()
        estimator.fit(x_train, y_train)
        predictions = estimator.predict(x_validation)
        elapsed = time.perf_counter() - start

        row = {
            "modelo": name,
            "f1_macro": f1_score(y_validation, predictions, average="macro"),
            "f1_weighted": f1_score(y_validation, predictions, average="weighted"),
            "acuracia": accuracy_score(y_validation, predictions),
            "segundos_treino_validacao": elapsed,
            "linhas_treino": len(train_idx),
            "linhas_validacao": len(validation_idx),
        }
        rows.append(row)

        if best_payload is None or row["f1_macro"] > best_payload["f1_macro"]:
            best_payload = {
                "name": name,
                "estimator": estimator,
                "f1_macro": row["f1_macro"],
                "validation_frame": labeled.loc[validation_idx].reset_index(drop=True),
                "y_true": y_validation.to_numpy(),
                "y_pred": np.asarray(predictions),
            }

    if best_payload is None:
        raise RuntimeError("Nenhum modelo candidato foi avaliado.")

    results = pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    return results, best_payload


def experiment_plan() -> pd.DataFrame:
    """Resume os experimentos implementados em relacao a especificacao."""

    return pd.DataFrame(
        [
            {
                "grupo": "Classico / esparso",
                "representacao": "TF-IDF palavras",
                "modelo": "Complement Naive Bayes",
                "funcao": "evaluate_candidates",
                "execucao_padrao": True,
            },
            {
                "grupo": "Classico / esparso",
                "representacao": "TF-IDF palavras",
                "modelo": "Regressao logistica",
                "funcao": "evaluate_candidates",
                "execucao_padrao": True,
            },
            {
                "grupo": "Classico / esparso",
                "representacao": "TF-IDF palavras + caracteres",
                "modelo": "Linear SVM",
                "funcao": "evaluate_candidates",
                "execucao_padrao": True,
            },
            {
                "grupo": "Denso",
                "representacao": "TF-IDF reduzido por SVD",
                "modelo": "Regressao logistica",
                "funcao": "evaluate_candidates",
                "execucao_padrao": True,
            },
            {
                "grupo": "Profundo",
                "representacao": "Embedding treinavel",
                "modelo": "TextCNN",
                "funcao": "train_torch_text_classifier(architecture='cnn')",
                "execucao_padrao": False,
            },
            {
                "grupo": "Profundo",
                "representacao": "Embedding treinavel",
                "modelo": "BiLSTM",
                "funcao": "train_torch_text_classifier(architecture='bilstm')",
                "execucao_padrao": False,
            },
            {
                "grupo": "Transformer",
                "representacao": "Subwords contextualizadas",
                "modelo": "BERTimbau",
                "funcao": "train_transformer_classifier",
                "execucao_padrao": False,
            },
        ]
    )


@dataclass
class DeepTextConfig:
    """Configuracao dos modelos neurais leves em PyTorch."""

    architecture: str = "cnn"
    max_features: int = 50_000
    max_length: int = 512
    embedding_dim: int = 128
    hidden_dim: int = 128
    dropout: float = 0.35
    batch_size: int = 32
    epochs: int = 3
    learning_rate: float = 1e-3
    random_state: int = 42
    split_random_state: int | None = None
    device: str = "auto"
    sample_size: int | None = None
    show_progress: bool = True


def _resolve_device(torch, requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _build_vocabulary(texts: Iterable[object], max_features: int) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(tokenize_text(text, remove_stopwords=False, remove_accents=False, min_length=2))
    vocab = {"<pad>": 0, "<unk>": 1}
    for token, _ in counter.most_common(max_features - len(vocab)):
        vocab[token] = len(vocab)
    return vocab


def _encode_text(text: object, vocab: dict[str, int], max_length: int) -> list[int]:
    tokens = tokenize_text(text, remove_stopwords=False, remove_accents=False, min_length=2)
    encoded = [vocab.get(token, vocab["<unk>"]) for token in tokens[:max_length]]
    if len(encoded) < max_length:
        encoded.extend([vocab["<pad>"]] * (max_length - len(encoded)))
    return encoded


def train_torch_text_classifier(
    train_df: pd.DataFrame,
    config: DeepTextConfig | None = None,
    *,
    use_validation: bool = True,
) -> dict[str, object]:
    """Treina TextCNN ou BiLSTM em PyTorch, usando CUDA quando disponivel."""

    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
        from tqdm import tqdm
    except ImportError as exc:  # pragma: no cover - dependencia opcional.
        raise ImportError("Instale torch para treinar CNN/BiLSTM: pip install torch") from exc

    config = config or DeepTextConfig()
    torch.manual_seed(config.random_state)
    device = _resolve_device(torch, config.device)

    labeled = labeled_subset(train_df)
    if config.sample_size is not None and config.sample_size < len(labeled):
        labeled = labeled.sample(config.sample_size, random_state=config.random_state).reset_index(drop=True)

    if use_validation:
        split_seed = config.random_state if config.split_random_state is None else config.split_random_state
        train_idx, validation_idx = grouped_holdout(labeled, random_state=split_seed)
        train_frame = labeled.loc[train_idx].reset_index(drop=True)
        validation_frame = labeled.loc[validation_idx].reset_index(drop=True)
    else:
        train_frame = labeled.reset_index(drop=True)
        validation_frame = pd.DataFrame(columns=labeled.columns)
    vocab = _build_vocabulary(train_frame["Body"], config.max_features)

    def make_dataset(frame: pd.DataFrame) -> TensorDataset:
        encoded = [_encode_text(text, vocab, config.max_length) for text in frame["Body"]]
        x_tensor = torch.tensor(encoded, dtype=torch.long)
        y_tensor = torch.tensor(frame["Category"].to_numpy(), dtype=torch.long)
        return TensorDataset(x_tensor, y_tensor)

    train_loader = DataLoader(make_dataset(train_frame), batch_size=config.batch_size, shuffle=True)
    validation_loader = DataLoader(make_dataset(validation_frame), batch_size=config.batch_size) if use_validation else None

    class TextCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(len(vocab), config.embedding_dim, padding_idx=0)
            self.convs = nn.ModuleList(
                nn.Conv1d(config.embedding_dim, config.hidden_dim, kernel_size=kernel)
                for kernel in (3, 4, 5)
            )
            self.dropout = nn.Dropout(config.dropout)
            self.classifier = nn.Linear(config.hidden_dim * 3, len(VALID_CATEGORIES))

        def forward(self, x):
            embedded = self.embedding(x).transpose(1, 2)
            pooled = [torch.relu(conv(embedded)).amax(dim=2) for conv in self.convs]
            return self.classifier(self.dropout(torch.cat(pooled, dim=1)))

    class BiLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(len(vocab), config.embedding_dim, padding_idx=0)
            self.lstm = nn.LSTM(
                input_size=config.embedding_dim,
                hidden_size=config.hidden_dim,
                batch_first=True,
                bidirectional=True,
            )
            self.dropout = nn.Dropout(config.dropout)
            self.classifier = nn.Linear(config.hidden_dim * 2, len(VALID_CATEGORIES))

        def forward(self, x):
            embedded = self.embedding(x)
            _, (hidden, _) = self.lstm(embedded)
            joined = torch.cat((hidden[-2], hidden[-1]), dim=1)
            return self.classifier(self.dropout(joined))

    architecture = config.architecture.lower()
    if architecture == "cnn":
        model = TextCNN()
    elif architecture == "bilstm":
        model = BiLSTM()
    else:
        raise ValueError("architecture deve ser 'cnn' ou 'bilstm'.")

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()
    history = []
    y_true: list[int] = []
    y_pred: list[int] = []

    epoch_iterator = tqdm(
        range(1, config.epochs + 1),
        desc=f"{architecture} epocas",
        disable=not config.show_progress,
    )
    for epoch in epoch_iterator:
        model.train()
        train_losses = []
        batch_iterator = tqdm(
            train_loader,
            desc=f"{architecture} treino {epoch}/{config.epochs}",
            leave=False,
            disable=not config.show_progress,
        )
        for x_batch, y_batch in batch_iterator:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            loss_value = float(loss.detach().cpu())
            train_losses.append(loss_value)
            if config.show_progress:
                batch_iterator.set_postfix(loss=f"{loss_value:.4f}")

        row = {
            "epoca": epoch,
            "loss_treino": float(np.mean(train_losses)),
        }
        if use_validation and validation_loader is not None:
            model.eval()
            y_true = []
            y_pred = []
            with torch.no_grad():
                validation_iterator = tqdm(
                    validation_loader,
                    desc=f"{architecture} validacao {epoch}/{config.epochs}",
                    leave=False,
                    disable=not config.show_progress,
                )
                for x_batch, y_batch in validation_iterator:
                    logits = model(x_batch.to(device))
                    y_true.extend(y_batch.numpy().tolist())
                    y_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())

            row.update(
                {
                    "f1_macro_validacao": f1_score(y_true, y_pred, average="macro"),
                    "f1_weighted_validacao": f1_score(y_true, y_pred, average="weighted"),
                    "acuracia_validacao": accuracy_score(y_true, y_pred),
                }
            )

        history.append(row)
        if config.show_progress:
            epoch_iterator.set_postfix({key: f"{value:.4f}" for key, value in row.items() if key != "epoca"})

    return {
        "name": f"torch_{architecture}",
        "model": model,
        "vocab": vocab,
        "config": config,
        "device": device,
        "history": pd.DataFrame(history),
        "validation_frame": validation_frame,
        "y_true": np.asarray(y_true),
        "y_pred": np.asarray(y_pred),
    }


def fit_torch_text_classifier_full(train_df: pd.DataFrame, config: DeepTextConfig | None = None) -> dict[str, object]:
    """Treina CNN/BiLSTM em todos os dados rotulados para submissao."""

    return train_torch_text_classifier(train_df, config=config, use_validation=False)


def predict_torch_text_classifier(payload: dict[str, object], texts: Iterable[object]) -> np.ndarray:
    """Prediz classes com um modelo treinado por train_torch_text_classifier."""

    import torch
    from tqdm import tqdm

    model = payload["model"]
    vocab = payload["vocab"]
    config = payload["config"]
    device = payload.get("device", "cpu")
    encoded = [_encode_text(text, vocab, config.max_length) for text in texts]
    x_tensor = torch.tensor(encoded, dtype=torch.long, device=device)
    model.eval()
    predictions = []
    with torch.no_grad():
        starts = range(0, len(encoded), config.batch_size)
        for start in tqdm(starts, desc="predicao torch", disable=not getattr(config, "show_progress", True)):
            logits = model(x_tensor[start : start + config.batch_size])
            predictions.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    return np.asarray(predictions, dtype=int)


def _metric_direction(metric_for_best_model: str, greater_is_better: bool | None) -> bool:
    if greater_is_better is not None:
        return greater_is_better
    return "loss" not in metric_for_best_model.lower()


def _format_metric(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) < 1e-3:
        return f"{value:.3e}"
    return f"{value:.4f}"


def _transformer_history_frame(trainer) -> pd.DataFrame:
    rows = []
    for item in trainer.state.log_history:
        row = {
            key: value
            for key, value in item.items()
            if isinstance(value, (int, float, str))
        }
        if row:
            rows.append(row)
    return pd.DataFrame(rows)


def _save_transformer_training_artifacts(trainer, output_dir: str | Path) -> dict[str, object]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    history = _transformer_history_frame(trainer)
    if not history.empty:
        history.to_csv(output_path / "historico_treinamento.csv", index=False)

    summary = {
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "global_step": trainer.state.global_step,
        "max_steps": trainer.state.max_steps,
        "log_history_rows": len(history),
    }
    with (output_path / "melhor_checkpoint.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return {"history": history, "summary": summary}


def _tokenize_transformer_text(
    tokenizer,
    text: object,
    *,
    max_length: int,
    text_strategy: str = "head",
) -> dict[str, list[int]]:
    """Tokeniza um texto para Transformer com truncamento simples ou head+tail."""

    value = preprocess_model_text(text)
    if text_strategy == "head":
        return tokenizer(
            value,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

    if text_strategy != "head_tail":
        raise ValueError("text_strategy deve ser 'head' ou 'head_tail'.")

    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    content_length = max(max_length - special_tokens, 1)
    head_length = content_length // 2
    tail_length = content_length - head_length
    token_ids = tokenizer(value, add_special_tokens=False)["input_ids"]
    if len(token_ids) > content_length:
        token_ids = token_ids[:head_length] + token_ids[-tail_length:]
    input_ids = [tokenizer.cls_token_id] + token_ids + [tokenizer.sep_token_id]
    input_ids = input_ids[:max_length]
    token_type_ids = [0] * len(input_ids)
    attention_mask = [1] * len(input_ids)
    pad_length = max_length - len(input_ids)
    if pad_length > 0:
        input_ids = input_ids + [tokenizer.pad_token_id] * pad_length
        token_type_ids = token_type_ids + [0] * pad_length
        attention_mask = attention_mask + [0] * pad_length
    return {
        "input_ids": input_ids,
        "token_type_ids": token_type_ids,
        "attention_mask": attention_mask,
    }


def _chunk_start_positions(
    token_count: int,
    *,
    content_length: int,
    stride: int,
    max_chunks: int | None,
) -> list[int]:
    """Escolhe janelas ao longo de um documento longo, preservando inicio e fim."""

    content_length = max(int(content_length), 1)
    stride = max(int(stride), 1)
    last_start = max(int(token_count) - content_length, 0)
    starts = list(range(0, last_start + 1, stride))
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    starts = sorted(set(starts))

    if max_chunks is not None and max_chunks > 0 and len(starts) > max_chunks:
        positions = np.linspace(0, len(starts) - 1, max_chunks).round().astype(int)
        starts = [starts[index] for index in sorted(set(positions.tolist()))]
        if starts[0] != 0:
            starts[0] = 0
        if starts[-1] != last_start:
            starts[-1] = last_start

    return starts or [0]


def _encode_transformer_chunk(
    tokenizer,
    token_ids: list[int],
    *,
    start: int,
    max_length: int,
) -> dict[str, list[int]]:
    """Monta uma janela tokenizada ja com tokens especiais e padding."""

    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    content_length = max(max_length - special_tokens, 1)
    piece = token_ids[start : start + content_length]
    if hasattr(tokenizer, "build_inputs_with_special_tokens"):
        input_ids = tokenizer.build_inputs_with_special_tokens(piece)
    else:
        input_ids = [tokenizer.cls_token_id] + piece + [tokenizer.sep_token_id]
    attention_mask = [1] * len(input_ids)
    encoded = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }

    if "token_type_ids" in getattr(tokenizer, "model_input_names", []):
        if hasattr(tokenizer, "create_token_type_ids_from_sequences"):
            encoded["token_type_ids"] = tokenizer.create_token_type_ids_from_sequences(piece)
        else:
            encoded["token_type_ids"] = [0] * len(input_ids)

    pad_length = max_length - len(input_ids)
    if pad_length > 0:
        encoded["input_ids"] = encoded["input_ids"] + [tokenizer.pad_token_id] * pad_length
        encoded["attention_mask"] = encoded["attention_mask"] + [0] * pad_length
        if "token_type_ids" in encoded:
            encoded["token_type_ids"] = encoded["token_type_ids"] + [0] * pad_length

    return encoded


def _build_transformer_chunk_index(
    frame: pd.DataFrame,
    tokenizer,
    *,
    max_length: int,
    stride: int,
    max_chunks: int | None,
) -> tuple[list[list[int]], pd.DataFrame]:
    """Tokeniza documentos uma vez e cria o indice de chunks por documento."""

    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    content_length = max(max_length - special_tokens, 1)
    token_ids_by_doc: list[list[int]] = []
    rows = []

    for doc_index, text in enumerate(frame["Body"]):
        token_ids = tokenizer(preprocess_model_text(text), add_special_tokens=False)["input_ids"]
        token_ids_by_doc.append(token_ids)
        starts = _chunk_start_positions(
            len(token_ids),
            content_length=content_length,
            stride=stride,
            max_chunks=max_chunks,
        )
        for chunk_position, start in enumerate(starts):
            rows.append(
                {
                    "doc_index": doc_index,
                    "chunk_index": chunk_position,
                    "chunk_start": start,
                    "tokens_documento": len(token_ids),
                }
            )

    return token_ids_by_doc, pd.DataFrame(rows)


def _softmax_numpy(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def _aggregate_chunk_logits(
    chunk_logits: np.ndarray,
    doc_ids: np.ndarray,
    *,
    n_docs: int,
    aggregation: str = "mean_probs",
) -> np.ndarray:
    """Agrega logits de chunks para uma pontuacao por documento."""

    if aggregation not in {"mean_logits", "mean_probs", "max_logits"}:
        raise ValueError("aggregation deve ser 'mean_logits', 'mean_probs' ou 'max_logits'.")

    if n_docs == 0:
        return np.empty((0, len(VALID_CATEGORIES)), dtype=np.float64)

    if aggregation == "max_logits":
        aggregated = np.full((n_docs, chunk_logits.shape[1]), -np.inf, dtype=np.float64)
        for doc_index, logits in zip(doc_ids, chunk_logits):
            aggregated[int(doc_index)] = np.maximum(aggregated[int(doc_index)], logits)
        return aggregated

    values = _softmax_numpy(chunk_logits) if aggregation == "mean_probs" else chunk_logits
    aggregated = np.zeros((n_docs, values.shape[1]), dtype=np.float64)
    counts = np.zeros(n_docs, dtype=np.float64)
    np.add.at(aggregated, doc_ids.astype(int), values)
    np.add.at(counts, doc_ids.astype(int), 1.0)
    aggregated = aggregated / np.maximum(counts[:, None], 1.0)
    if aggregation == "mean_probs":
        aggregated = np.log(np.clip(aggregated, 1e-8, 1.0))
    return aggregated


def train_transformer_classifier(
    train_df: pd.DataFrame,
    *,
    model_name: str = "neuralmind/bert-base-portuguese-cased",
    output_dir: str | Path = "outputs/transformer_bertimbau",
    random_state: int = 42,
    split_random_state: int | None = None,
    max_length: int = 256,
    text_strategy: str = "head",
    epochs: float = 2.0,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    fp16: bool = True,
    sample_size: int | None = None,
    show_progress: bool = True,
    logging_steps: int = 50,
    use_validation: bool = True,
    eval_strategy: str = "steps",
    eval_steps: int = 500,
    save_steps: int | None = None,
    save_total_limit: int = 2,
    metric_for_best_model: str = "f1_macro",
    greater_is_better: bool | None = None,
    early_stopping_patience: int | None = 2,
    warmup_ratio: float = 0.06,
    gradient_accumulation_steps: int = 1,
    label_smoothing_factor: float = 0.0,
    train_indices: Iterable[int] | None = None,
    validation_indices: Iterable[int] | None = None,
    checkpoint_path: str | Path | None = None,
    resume_from_checkpoint: str | Path | None = None,
    skip_training: bool = False,
) -> dict[str, object]:
    """Ajusta ou avalia um Transformer HuggingFace, preferindo GPU NVIDIA via CUDA.

    ``checkpoint_path`` com ``skip_training=True`` carrega um checkpoint final para
    reconstruir as previsões do holdout sem reexecutar o ajuste. Já
    ``resume_from_checkpoint`` continua um treinamento interrompido.
    """

    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            EarlyStoppingCallback,
            AutoTokenizer,
            PrinterCallback,
            Trainer,
            TrainerCallback,
            TrainingArguments,
        )
        from transformers.utils import logging as transformers_logging
    except ImportError as exc:  # pragma: no cover - dependencia opcional.
        raise ImportError(
            "Instale torch, transformers e accelerate para treinar o BERTimbau."
        ) from exc

    transformers_logging.set_verbosity_error()

    if skip_training and checkpoint_path is None:
        raise ValueError("skip_training=True exige checkpoint_path.")
    if skip_training and resume_from_checkpoint is not None:
        raise ValueError("Nao e possivel pular e retomar o mesmo treinamento.")

    labeled = labeled_subset(train_df)
    if sample_size is not None and sample_size < len(labeled):
        labeled = labeled.sample(sample_size, random_state=random_state).reset_index(drop=True)

    if train_indices is not None or validation_indices is not None:
        if not use_validation:
            raise ValueError("train_indices/validation_indices exigem use_validation=True.")
        if train_indices is None or validation_indices is None:
            raise ValueError("Informe train_indices e validation_indices juntos.")
        train_frame = labeled.iloc[list(train_indices)].reset_index(drop=True)
        validation_frame = labeled.iloc[list(validation_indices)].reset_index(drop=True)
    elif use_validation:
        split_seed = random_state if split_random_state is None else split_random_state
        train_idx, validation_idx = grouped_holdout(labeled, random_state=split_seed)
        train_frame = labeled.loc[train_idx].reset_index(drop=True)
        validation_frame = labeled.loc[validation_idx].reset_index(drop=True)
    else:
        train_frame = labeled.reset_index(drop=True)
        validation_frame = pd.DataFrame(columns=labeled.columns)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    class LegalTextDataset(Dataset):
        def __init__(self, frame: pd.DataFrame) -> None:
            self.frame = frame.reset_index(drop=True)

        def __len__(self) -> int:
            return len(self.frame)

        def __getitem__(self, index: int) -> dict[str, object]:
            row = self.frame.iloc[index]
            encoded = _tokenize_transformer_text(
                tokenizer,
                row["Body"],
                max_length=max_length,
                text_strategy=text_strategy,
            )
            encoded["labels"] = int(row["Category"])
            return {key: torch.tensor(value) for key, value in encoded.items()}

    model_source = str(checkpoint_path) if skip_training else model_name
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        num_labels=len(VALID_CATEGORIES),
        id2label={label: str(label) for label in VALID_CATEGORIES},
        label2id={str(label): label for label in VALID_CATEGORIES},
    )

    updates_per_epoch = max(1, math.ceil(len(train_frame) / max(batch_size * gradient_accumulation_steps, 1)))
    total_update_steps = max(1, math.ceil(updates_per_epoch * epochs))
    warmup_steps = int(total_update_steps * warmup_ratio)

    arguments = {
        "output_dir": str(output_dir),
        "num_train_epochs": epochs,
        "learning_rate": learning_rate,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "weight_decay": 0.01,
        "warmup_steps": warmup_steps,
        "label_smoothing_factor": label_smoothing_factor,
        "logging_strategy": "steps",
        "logging_steps": logging_steps,
        "save_total_limit": save_total_limit,
        "disable_tqdm": not show_progress,
        "report_to": "none",
        "fp16": bool(fp16 and torch.cuda.is_available()),
        "seed": random_state,
    }
    if use_validation:
        save_strategy = eval_strategy
        save_steps = eval_steps if save_steps is None else save_steps
        arguments.update(
            {
                "save_strategy": save_strategy,
                "save_steps": save_steps,
                "load_best_model_at_end": True,
                "metric_for_best_model": metric_for_best_model,
                "greater_is_better": _metric_direction(metric_for_best_model, greater_is_better),
            }
        )
        if "eval_strategy" in inspect.signature(TrainingArguments).parameters:
            arguments["eval_strategy"] = eval_strategy
        else:
            arguments["evaluation_strategy"] = eval_strategy
        if eval_strategy == "steps":
            arguments["eval_steps"] = eval_steps
    else:
        arguments["save_strategy"] = "epoch"
        if "eval_strategy" in inspect.signature(TrainingArguments).parameters:
            arguments["eval_strategy"] = "no"
        else:
            arguments["evaluation_strategy"] = "no"

    def compute_metrics(eval_prediction):
        logits, labels = eval_prediction
        predictions = np.argmax(logits, axis=1)
        return {
            "f1_macro": f1_score(labels, predictions, average="macro"),
            "f1_weighted": f1_score(labels, predictions, average="weighted"),
            "accuracy": accuracy_score(labels, predictions),
        }

    class TextProgressCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not show_progress or not logs:
                return
            useful = {
                key: _format_metric(float(value))
                for key, value in logs.items()
                if isinstance(value, (int, float)) and key not in {"epoch"}
            }
            print(f"[BERTimbau step {state.global_step}/{state.max_steps}] {useful}")

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if show_progress and metrics:
                useful = {
                    key: _format_metric(float(value))
                    for key, value in metrics.items()
                    if isinstance(value, (int, float))
                }
                print(f"[BERTimbau avaliacao] {useful}")

    callbacks = []
    if show_progress:
        callbacks.append(TextProgressCallback())
    if use_validation and early_stopping_patience is not None and early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=early_stopping_patience))

    trainer_kwargs = {
        "model": model,
        "args": TrainingArguments(**arguments),
        "train_dataset": LegalTextDataset(train_frame),
        "compute_metrics": compute_metrics if use_validation else None,
        "callbacks": callbacks or None,
    }
    if use_validation:
        trainer_kwargs["eval_dataset"] = LegalTextDataset(validation_frame)
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    try:
        trainer.remove_callback(PrinterCallback)
    except ValueError:
        pass
    if skip_training:
        training_artifacts = {"history": _transformer_history_frame(trainer)}
    else:
        trainer.train(
            resume_from_checkpoint=(
                str(resume_from_checkpoint) if resume_from_checkpoint is not None else None
            )
        )
        training_artifacts = _save_transformer_training_artifacts(trainer, output_dir)
    if use_validation:
        predictions = trainer.predict(LegalTextDataset(validation_frame))
        y_pred = np.argmax(predictions.predictions, axis=1)
        metrics = predictions.metrics
        y_true = validation_frame["Category"].to_numpy()
        validation_logits = predictions.predictions
    else:
        y_pred = np.asarray([], dtype=int)
        metrics = {}
        y_true = np.asarray([], dtype=int)
        validation_logits = np.empty((0, len(VALID_CATEGORIES)), dtype=np.float32)

    return {
        "name": model_name,
        "trainer": trainer,
        "tokenizer": tokenizer,
        "validation_frame": validation_frame,
        "y_true": y_true,
        "y_pred": y_pred,
        "validation_logits": validation_logits,
        "metrics": metrics,
        "max_length": max_length,
        "text_strategy": text_strategy,
        "history": training_artifacts["history"],
        "best_model_checkpoint": (
            str(checkpoint_path) if skip_training else trainer.state.best_model_checkpoint
        ),
        "best_metric": trainer.state.best_metric,
    }


def fit_transformer_classifier_full(train_df: pd.DataFrame, **kwargs) -> dict[str, object]:
    """Ajusta um Transformer usando todos os dados rotulados para submissao."""

    kwargs["use_validation"] = False
    return train_transformer_classifier(train_df, **kwargs)


def train_transformer_chunk_classifier(
    train_df: pd.DataFrame,
    *,
    model_name: str = "neuralmind/bert-base-portuguese-cased",
    output_dir: str | Path = "outputs/transformer_bertimbau_chunks",
    random_state: int = 42,
    split_random_state: int | None = None,
    max_length: int = 384,
    stride: int = 256,
    max_chunks: int | None = 4,
    aggregation: str = "mean_probs",
    epochs: float = 2.0,
    batch_size: int = 8,
    learning_rate: float = 1.5e-5,
    fp16: bool = True,
    sample_size: int | None = None,
    show_progress: bool = True,
    logging_steps: int = 100,
    use_validation: bool = True,
    eval_strategy: str = "steps",
    eval_steps: int = 500,
    save_steps: int | None = None,
    save_total_limit: int = 2,
    metric_for_best_model: str = "f1_macro",
    greater_is_better: bool | None = None,
    early_stopping_patience: int | None = 2,
    warmup_ratio: float = 0.08,
    gradient_accumulation_steps: int = 1,
    label_smoothing_factor: float = 0.03,
    train_indices: Iterable[int] | None = None,
    validation_indices: Iterable[int] | None = None,
) -> dict[str, object]:
    """Treina Transformer em chunks e avalia agregando por documento."""

    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            EarlyStoppingCallback,
            PrinterCallback,
            Trainer,
            TrainerCallback,
            TrainingArguments,
        )
        from transformers.utils import logging as transformers_logging
    except ImportError as exc:  # pragma: no cover - dependencia opcional.
        raise ImportError(
            "Instale torch, transformers e accelerate para treinar o BERTimbau."
        ) from exc

    transformers_logging.set_verbosity_error()

    labeled = labeled_subset(train_df)
    if sample_size is not None and sample_size < len(labeled):
        labeled = labeled.sample(sample_size, random_state=random_state).reset_index(drop=True)

    if train_indices is not None or validation_indices is not None:
        if not use_validation:
            raise ValueError("train_indices/validation_indices exigem use_validation=True.")
        if train_indices is None or validation_indices is None:
            raise ValueError("Informe train_indices e validation_indices juntos.")
        train_frame = labeled.iloc[list(train_indices)].reset_index(drop=True)
        validation_frame = labeled.iloc[list(validation_indices)].reset_index(drop=True)
    elif use_validation:
        split_seed = random_state if split_random_state is None else split_random_state
        train_idx, validation_idx = grouped_holdout(labeled, random_state=split_seed)
        train_frame = labeled.loc[train_idx].reset_index(drop=True)
        validation_frame = labeled.loc[validation_idx].reset_index(drop=True)
    else:
        train_frame = labeled.reset_index(drop=True)
        validation_frame = pd.DataFrame(columns=labeled.columns)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    class LegalChunkDataset(Dataset):
        def __init__(self, frame: pd.DataFrame) -> None:
            self.frame = frame.reset_index(drop=True)
            self.token_ids_by_doc, self.chunk_frame = _build_transformer_chunk_index(
                self.frame,
                tokenizer,
                max_length=max_length,
                stride=stride,
                max_chunks=max_chunks,
            )
            self.doc_ids = self.chunk_frame["doc_index"].to_numpy(dtype=int)
            self.starts = self.chunk_frame["chunk_start"].to_numpy(dtype=int)
            self.labels = (
                self.frame["Category"].to_numpy(dtype=int)
                if "Category" in self.frame.columns
                else None
            )

        def __len__(self) -> int:
            return len(self.chunk_frame)

        def __getitem__(self, index: int) -> dict[str, object]:
            doc_index = int(self.doc_ids[index])
            encoded = _encode_transformer_chunk(
                tokenizer,
                self.token_ids_by_doc[doc_index],
                start=int(self.starts[index]),
                max_length=max_length,
            )
            if self.labels is not None:
                encoded["labels"] = int(self.labels[doc_index])
            return {key: torch.tensor(value, dtype=torch.long) for key, value in encoded.items()}

    train_dataset = LegalChunkDataset(train_frame)
    validation_dataset = LegalChunkDataset(validation_frame) if use_validation else None

    if show_progress:
        train_ratio = len(train_dataset) / max(len(train_frame), 1)
        print(
            f"[chunks] treino: {len(train_dataset)} chunks / {len(train_frame)} docs "
            f"({train_ratio:.2f} chunks/doc)"
        )
        if validation_dataset is not None:
            validation_ratio = len(validation_dataset) / max(len(validation_frame), 1)
            print(
                f"[chunks] validacao: {len(validation_dataset)} chunks / {len(validation_frame)} docs "
                f"({validation_ratio:.2f} chunks/doc)"
            )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(VALID_CATEGORIES),
        id2label={label: str(label) for label in VALID_CATEGORIES},
        label2id={str(label): label for label in VALID_CATEGORIES},
    )

    updates_per_epoch = max(
        1,
        math.ceil(len(train_dataset) / max(batch_size * gradient_accumulation_steps, 1)),
    )
    total_update_steps = max(1, math.ceil(updates_per_epoch * epochs))
    warmup_steps = int(total_update_steps * warmup_ratio)

    arguments = {
        "output_dir": str(output_dir),
        "num_train_epochs": epochs,
        "learning_rate": learning_rate,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "weight_decay": 0.01,
        "warmup_steps": warmup_steps,
        "label_smoothing_factor": label_smoothing_factor,
        "logging_strategy": "steps",
        "logging_steps": logging_steps,
        "save_total_limit": save_total_limit,
        "disable_tqdm": not show_progress,
        "report_to": "none",
        "fp16": bool(fp16 and torch.cuda.is_available()),
        "seed": random_state,
    }
    if use_validation:
        save_strategy = eval_strategy
        save_steps = eval_steps if save_steps is None else save_steps
        arguments.update(
            {
                "save_strategy": save_strategy,
                "save_steps": save_steps,
                "load_best_model_at_end": True,
                "metric_for_best_model": metric_for_best_model,
                "greater_is_better": _metric_direction(metric_for_best_model, greater_is_better),
            }
        )
        if "eval_strategy" in inspect.signature(TrainingArguments).parameters:
            arguments["eval_strategy"] = eval_strategy
        else:
            arguments["evaluation_strategy"] = eval_strategy
        if eval_strategy == "steps":
            arguments["eval_steps"] = eval_steps
    else:
        arguments["save_strategy"] = "epoch"
        if "eval_strategy" in inspect.signature(TrainingArguments).parameters:
            arguments["eval_strategy"] = "no"
        else:
            arguments["evaluation_strategy"] = "no"

    def compute_metrics(eval_prediction):
        if validation_dataset is None:
            return {}
        chunk_logits, _ = eval_prediction
        doc_logits = _aggregate_chunk_logits(
            np.asarray(chunk_logits),
            validation_dataset.doc_ids,
            n_docs=len(validation_frame),
            aggregation=aggregation,
        )
        labels = validation_frame["Category"].to_numpy(dtype=int)
        predictions = doc_logits.argmax(axis=1)
        return {
            "f1_macro": f1_score(labels, predictions, average="macro"),
            "f1_weighted": f1_score(labels, predictions, average="weighted"),
            "accuracy": accuracy_score(labels, predictions),
        }

    class TextProgressCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not show_progress or not logs:
                return
            useful = {
                key: _format_metric(float(value))
                for key, value in logs.items()
                if isinstance(value, (int, float)) and key not in {"epoch"}
            }
            print(f"[BERTimbau chunks step {state.global_step}/{state.max_steps}] {useful}")

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if show_progress and metrics:
                useful = {
                    key: _format_metric(float(value))
                    for key, value in metrics.items()
                    if isinstance(value, (int, float))
                }
                print(f"[BERTimbau chunks avaliacao] {useful}")

    callbacks = []
    if show_progress:
        callbacks.append(TextProgressCallback())
    if use_validation and early_stopping_patience is not None and early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=early_stopping_patience))

    trainer_kwargs = {
        "model": model,
        "args": TrainingArguments(**arguments),
        "train_dataset": train_dataset,
        "compute_metrics": compute_metrics if use_validation else None,
        "callbacks": callbacks or None,
    }
    if use_validation and validation_dataset is not None:
        trainer_kwargs["eval_dataset"] = validation_dataset
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    try:
        trainer.remove_callback(PrinterCallback)
    except ValueError:
        pass

    trainer.train()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    chunk_config = {
        "model_name": model_name,
        "max_length": max_length,
        "stride": stride,
        "max_chunks": max_chunks,
        "aggregation": aggregation,
    }
    with (output_path / "chunk_config.json").open("w", encoding="utf-8") as file:
        json.dump(chunk_config, file, ensure_ascii=False, indent=2)
    training_artifacts = _save_transformer_training_artifacts(trainer, output_path)

    prediction_checkpoint = trainer.state.best_model_checkpoint
    if not use_validation:
        prediction_checkpoint = str(output_path / "final_model")
        trainer.save_model(prediction_checkpoint)
        tokenizer.save_pretrained(prediction_checkpoint)

    if use_validation and validation_dataset is not None:
        predictions = trainer.predict(validation_dataset)
        validation_chunk_logits = np.asarray(predictions.predictions)
        validation_logits = _aggregate_chunk_logits(
            validation_chunk_logits,
            validation_dataset.doc_ids,
            n_docs=len(validation_frame),
            aggregation=aggregation,
        )
        y_pred = validation_logits.argmax(axis=1)
        metrics = predictions.metrics
        y_true = validation_frame["Category"].to_numpy(dtype=int)
    else:
        y_pred = np.asarray([], dtype=int)
        metrics = {}
        y_true = np.asarray([], dtype=int)
        validation_chunk_logits = np.empty((0, len(VALID_CATEGORIES)), dtype=np.float32)
        validation_logits = np.empty((0, len(VALID_CATEGORIES)), dtype=np.float32)

    return {
        "name": model_name,
        "trainer": trainer,
        "tokenizer": tokenizer,
        "validation_frame": validation_frame,
        "y_true": y_true,
        "y_pred": y_pred,
        "validation_logits": validation_logits,
        "validation_chunk_logits": validation_chunk_logits,
        "metrics": metrics,
        "max_length": max_length,
        "stride": stride,
        "max_chunks": max_chunks,
        "aggregation": aggregation,
        "history": training_artifacts["history"],
        "best_model_checkpoint": prediction_checkpoint,
        "best_metric": trainer.state.best_metric,
        "chunk_config": chunk_config,
    }


def fit_transformer_chunk_classifier_full(train_df: pd.DataFrame, **kwargs) -> dict[str, object]:
    """Ajusta um Transformer em chunks usando todos os dados rotulados."""

    kwargs["use_validation"] = False
    return train_transformer_chunk_classifier(train_df, **kwargs)


def train_transformer_kfold_classifier(
    train_df: pd.DataFrame,
    *,
    output_dir: str | Path = "outputs/transformer_bertimbau_head_tail_5fold",
    n_splits: int = 5,
    random_state: int = 42,
    model_name: str = "neuralmind/bert-base-portuguese-cased",
    max_length: int = 512,
    text_strategy: str = "head_tail",
    epochs: float = 3.0,
    batch_size: int = 8,
    learning_rate: float = 1.5e-5,
    fp16: bool = True,
    show_progress: bool = True,
    logging_steps: int = 100,
    eval_strategy: str = "steps",
    eval_steps: int = 500,
    save_total_limit: int = 1,
    metric_for_best_model: str = "f1_macro",
    greater_is_better: bool | None = None,
    early_stopping_patience: int | None = 3,
    warmup_ratio: float = 0.08,
    gradient_accumulation_steps: int = 1,
    label_smoothing_factor: float = 0.03,
) -> dict[str, object]:
    """Treina um Transformer em K folds agrupados e salva logits OOF."""

    labeled = labeled_subset(train_df)
    groups = document_groups(labeled["Body"])
    labels = labeled["Category"].to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    oof_logits = np.full((len(labeled), len(VALID_CATEGORIES)), np.nan, dtype=np.float32)
    fold_ids = np.full(len(labeled), -1, dtype=int)
    rows = []
    checkpoints = []

    for fold, (train_idx, validation_idx) in enumerate(
        splitter.split(labeled["Body"], labels, groups),
        start=1,
    ):
        fold_dir = output_path / f"fold_{fold}"
        if show_progress:
            print(
                f"[KFold BERTimbau] fold {fold}/{n_splits}: "
                f"treino={len(train_idx)} validacao={len(validation_idx)}"
            )
        payload = train_transformer_classifier(
            labeled,
            model_name=model_name,
            output_dir=fold_dir,
            random_state=random_state + fold - 1,
            max_length=max_length,
            text_strategy=text_strategy,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            fp16=fp16,
            show_progress=show_progress,
            logging_steps=logging_steps,
            use_validation=True,
            eval_strategy=eval_strategy,
            eval_steps=eval_steps,
            save_total_limit=save_total_limit,
            metric_for_best_model=metric_for_best_model,
            greater_is_better=greater_is_better,
            early_stopping_patience=early_stopping_patience,
            warmup_ratio=warmup_ratio,
            gradient_accumulation_steps=gradient_accumulation_steps,
            label_smoothing_factor=label_smoothing_factor,
            train_indices=train_idx,
            validation_indices=validation_idx,
        )
        logits = np.asarray(payload["validation_logits"], dtype=np.float32)
        y_true = np.asarray(payload["y_true"], dtype=int)
        y_pred = np.asarray(payload["y_pred"], dtype=int)
        oof_logits[validation_idx] = logits
        fold_ids[validation_idx] = fold
        checkpoint = payload["best_model_checkpoint"] or str(fold_dir)
        checkpoints.append(checkpoint)
        rows.append(
            {
                "fold": fold,
                "checkpoint": checkpoint,
                "f1_macro": f1_score(y_true, y_pred, average="macro"),
                "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
                "acuracia": accuracy_score(y_true, y_pred),
                "best_metric": payload["best_metric"],
                "validacao_linhas": len(validation_idx),
            }
        )

        trainer = payload.get("trainer")
        if trainer is not None:
            del trainer
        del payload
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    if np.isnan(oof_logits).any():
        raise RuntimeError("Algumas linhas ficaram sem logits OOF.")

    oof_pred = oof_logits.argmax(axis=1)
    oof_frame = pd.DataFrame(
        {
            "Id": labeled["Id"],
            "Category": labels,
            "fold": fold_ids,
            "predicao": oof_pred,
        }
    )
    for class_label in VALID_CATEGORIES:
        oof_frame[f"logit_{class_label}"] = oof_logits[:, class_label]
    oof_frame.to_csv(output_path / "oof_predictions.csv", index=False)

    fold_metrics = pd.DataFrame(rows)
    fold_metrics.to_csv(output_path / "fold_metrics.csv", index=False)
    summary = {
        "modelo": "bertimbau_head_tail_5fold",
        "n_splits": n_splits,
        "model_name": model_name,
        "max_length": max_length,
        "text_strategy": text_strategy,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "f1_macro_oof": f1_score(labels, oof_pred, average="macro"),
        "f1_weighted_oof": f1_score(labels, oof_pred, average="weighted"),
        "acuracia_oof": accuracy_score(labels, oof_pred),
        "checkpoints": checkpoints,
    }
    with (output_path / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    return {
        "summary": summary,
        "fold_metrics": fold_metrics,
        "oof_frame": oof_frame,
        "checkpoints": checkpoints,
    }


def write_kfold_transformer_submission(
    checkpoint_paths: Iterable[str | Path],
    test_df: pd.DataFrame,
    path: str | Path,
    *,
    tokenizer_name: str = "neuralmind/bert-base-portuguese-cased",
    max_length: int = 512,
    text_strategy: str = "head_tail",
    batch_size: int = 16,
    class_bias: Iterable[float] | None = None,
    show_progress: bool = True,
) -> Path:
    """Gera submissao pela media uniforme dos logits dos folds Transformer."""

    paths = list(checkpoint_paths)
    weights = np.repeat(1 / len(paths), len(paths))
    return write_transformer_ensemble_submission(
        paths,
        weights,
        test_df,
        path,
        class_bias=class_bias,
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        text_strategy=text_strategy,
        batch_size=batch_size,
        show_progress=show_progress,
    )


def predict_transformer_classifier(
    payload: dict[str, object],
    texts: Iterable[object],
    *,
    batch_size: int = 16,
    show_progress: bool = True,
    text_strategy: str | None = None,
) -> np.ndarray:
    """Prediz classes com um Transformer ja ajustado."""

    import torch
    from tqdm import tqdm

    trainer = payload["trainer"]
    tokenizer = payload["tokenizer"]
    model = trainer.model
    device = model.device
    max_length = int(payload.get("max_length", 256))
    strategy = text_strategy or str(payload.get("text_strategy", "head"))
    text_list = list(texts)
    predictions = []
    model.eval()

    with torch.no_grad():
        starts = range(0, len(text_list), batch_size)
        for start in tqdm(starts, desc="predicao transformer", disable=not show_progress):
            batch_texts = [preprocess_model_text(text) for text in text_list[start : start + batch_size]]
            if strategy == "head":
                encoded = tokenizer(
                    batch_texts,
                    truncation=True,
                    max_length=max_length,
                    padding=True,
                    return_tensors="pt",
                )
            else:
                encoded_items = [
                    _tokenize_transformer_text(
                        tokenizer,
                        text,
                        max_length=max_length,
                        text_strategy=strategy,
                    )
                    for text in batch_texts
                ]
                encoded = tokenizer.pad(encoded_items, padding=True, return_tensors="pt")
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(**encoded).logits
            predictions.extend(logits.argmax(dim=1).cpu().numpy().tolist())

    return np.asarray(predictions, dtype=int)


def predict_transformer_logits_from_checkpoint(
    checkpoint_path: str | Path,
    texts: Iterable[object],
    *,
    tokenizer_name: str = "neuralmind/bert-base-portuguese-cased",
    max_length: int = 384,
    text_strategy: str = "head",
    batch_size: int = 16,
    show_progress: bool = True,
) -> np.ndarray:
    """Retorna logits de um checkpoint Transformer salvo."""

    import torch
    from tqdm import tqdm
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.utils import logging as transformers_logging

    transformers_logging.set_verbosity_error()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint_path))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    text_list = [preprocess_model_text(text) for text in texts]
    logits = []
    with torch.no_grad():
        starts = range(0, len(text_list), batch_size)
        for start in tqdm(starts, desc=f"logits {Path(checkpoint_path).name}", disable=not show_progress):
            batch_texts = text_list[start : start + batch_size]
            if text_strategy == "head":
                encoded = tokenizer(
                    batch_texts,
                    truncation=True,
                    max_length=max_length,
                    padding=True,
                    return_tensors="pt",
                )
            else:
                encoded_items = [
                    _tokenize_transformer_text(
                        tokenizer,
                        text,
                        max_length=max_length,
                        text_strategy=text_strategy,
                    )
                    for text in batch_texts
                ]
                encoded = tokenizer.pad(encoded_items, padding=True, return_tensors="pt")
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits.append(model(**encoded).logits.detach().cpu().numpy())

    return np.vstack(logits)


def predict_transformer_chunk_logits_from_checkpoint(
    checkpoint_path: str | Path,
    texts: Iterable[object],
    *,
    tokenizer_name: str = "neuralmind/bert-base-portuguese-cased",
    max_length: int = 384,
    stride: int = 256,
    max_chunks: int | None = 4,
    aggregation: str = "mean_probs",
    batch_size: int = 16,
    show_progress: bool = True,
) -> np.ndarray:
    """Retorna pontuacoes por documento agregando logits de chunks."""

    import torch
    from tqdm import tqdm
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.utils import logging as transformers_logging

    transformers_logging.set_verbosity_error()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint_path))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    frame = pd.DataFrame({"Body": list(texts)})
    token_ids_by_doc, chunk_frame = _build_transformer_chunk_index(
        frame,
        tokenizer,
        max_length=max_length,
        stride=stride,
        max_chunks=max_chunks,
    )
    doc_ids = chunk_frame["doc_index"].to_numpy(dtype=int)
    starts = chunk_frame["chunk_start"].to_numpy(dtype=int)
    chunk_logits = []

    with torch.no_grad():
        batch_starts = range(0, len(chunk_frame), batch_size)
        for start in tqdm(
            batch_starts,
            desc=f"chunk logits {Path(checkpoint_path).name}",
            disable=not show_progress,
        ):
            batch_items = []
            for row_index in range(start, min(start + batch_size, len(chunk_frame))):
                doc_index = int(doc_ids[row_index])
                batch_items.append(
                    _encode_transformer_chunk(
                        tokenizer,
                        token_ids_by_doc[doc_index],
                        start=int(starts[row_index]),
                        max_length=max_length,
                    )
                )
            keys = batch_items[0].keys()
            encoded = {
                key: torch.tensor([item[key] for item in batch_items], dtype=torch.long, device=device)
                for key in keys
            }
            chunk_logits.append(model(**encoded).logits.detach().cpu().numpy())

    all_chunk_logits = np.vstack(chunk_logits)
    return _aggregate_chunk_logits(
        all_chunk_logits,
        doc_ids,
        n_docs=len(frame),
        aggregation=aggregation,
    )


def predict_transformer_logits_ensemble(
    checkpoint_paths: Iterable[str | Path],
    weights: Iterable[float],
    texts: Iterable[object],
    *,
    class_bias: Iterable[float] | None = None,
    tokenizer_name: str = "neuralmind/bert-base-portuguese-cased",
    max_length: int = 384,
    max_lengths: Iterable[int] | None = None,
    text_strategy: str = "head",
    text_strategies: Iterable[str] | None = None,
    batch_size: int = 16,
    show_progress: bool = True,
) -> np.ndarray:
    """Combina logits de checkpoints Transformer por media ponderada e vieses por classe."""

    paths = list(checkpoint_paths)
    weight_values = np.asarray(list(weights), dtype=np.float64)
    if len(paths) != len(weight_values):
        raise ValueError("checkpoint_paths e weights devem ter o mesmo tamanho.")
    if not np.isclose(weight_values.sum(), 1.0):
        weight_values = weight_values / weight_values.sum()

    def _per_checkpoint_values(values, default, name: str) -> list:
        if values is None:
            return [default] * len(paths)
        if isinstance(values, (str, bytes)):
            expanded = [values] * len(paths)
        else:
            expanded = list(values)
        if len(expanded) != len(paths):
            raise ValueError(f"{name} deve ter o mesmo tamanho de checkpoint_paths.")
        return expanded

    length_values = _per_checkpoint_values(max_lengths, max_length, "max_lengths")
    strategy_values = _per_checkpoint_values(text_strategies, text_strategy, "text_strategies")

    combined = None
    text_list = list(texts)
    for path, weight, path_max_length, path_text_strategy in zip(
        paths,
        weight_values,
        length_values,
        strategy_values,
    ):
        logits = predict_transformer_logits_from_checkpoint(
            path,
            text_list,
            tokenizer_name=tokenizer_name,
            max_length=int(path_max_length),
            text_strategy=str(path_text_strategy),
            batch_size=batch_size,
            show_progress=show_progress,
        )
        combined = logits * weight if combined is None else combined + logits * weight

    if class_bias is not None:
        combined = combined + np.asarray(list(class_bias), dtype=np.float64)
    return combined


def write_transformer_ensemble_submission(
    checkpoint_paths: Iterable[str | Path],
    weights: Iterable[float],
    test_df: pd.DataFrame,
    path: str | Path,
    *,
    class_bias: Iterable[float] | None = None,
    tokenizer_name: str = "neuralmind/bert-base-portuguese-cased",
    max_length: int = 384,
    max_lengths: Iterable[int] | None = None,
    text_strategy: str = "head",
    text_strategies: Iterable[str] | None = None,
    batch_size: int = 16,
    show_progress: bool = True,
) -> Path:
    """Gera submissao de ensemble Transformer a partir de checkpoints finais."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logits = predict_transformer_logits_ensemble(
        checkpoint_paths,
        weights,
        test_df["Body"],
        class_bias=class_bias,
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        max_lengths=max_lengths,
        text_strategy=text_strategy,
        text_strategies=text_strategies,
        batch_size=batch_size,
        show_progress=show_progress,
    )
    submission = test_df[["Id"]].copy()
    submission["Category"] = logits.argmax(axis=1).astype(int)
    submission.to_csv(output_path, index=False)
    return output_path


def write_transformer_chunk_submission(
    checkpoint_path: str | Path,
    test_df: pd.DataFrame,
    path: str | Path,
    *,
    tokenizer_name: str = "neuralmind/bert-base-portuguese-cased",
    max_length: int = 384,
    stride: int = 256,
    max_chunks: int | None = 4,
    aggregation: str = "mean_probs",
    batch_size: int = 16,
    class_bias: Iterable[float] | None = None,
    show_progress: bool = True,
) -> Path:
    """Gera submissao de um Transformer treinado em chunks."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logits = predict_transformer_chunk_logits_from_checkpoint(
        checkpoint_path,
        test_df["Body"],
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        stride=stride,
        max_chunks=max_chunks,
        aggregation=aggregation,
        batch_size=batch_size,
        show_progress=show_progress,
    )
    if class_bias is not None:
        logits = logits + np.asarray(list(class_bias), dtype=np.float64)
    submission = test_df[["Id"]].copy()
    submission["Category"] = logits.argmax(axis=1).astype(int)
    submission.to_csv(output_path, index=False)
    return output_path


def exact_match_label_map(train_df: pd.DataFrame) -> pd.Series:
    """Mapeia texto limpo para rotulo quando nao ha conflito entre duplicatas."""

    labeled = labeled_subset(train_df).copy()
    labeled["texto_limpo"] = labeled["Body"].map(clean_text)
    grouped = labeled.groupby("texto_limpo")["Category"].agg(
        label_nunique="nunique",
        label_first="first",
        group_size="size",
    )
    return grouped.loc[grouped["label_nunique"].eq(1), "label_first"]


def apply_exact_match_overrides(
    submission_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sobrescreve predicoes do teste quando o texto aparece rotulado no treino."""

    label_map = exact_match_label_map(train_df)
    test_clean = test_df["Body"].map(clean_text)
    overrides = test_clean.map(label_map)

    output = submission_df.copy()
    output["Category"] = output["Category"].astype(int)
    mask = overrides.notna()
    before = output.loc[mask, "Category"].to_numpy()
    output.loc[mask, "Category"] = overrides.loc[mask].astype(int).to_numpy()

    audit = pd.DataFrame(
        {
            "Id": test_df.loc[mask, "Id"].to_numpy(),
            "predicao_original": before,
            "predicao_lookup": output.loc[mask, "Category"].to_numpy(),
        }
    )
    audit["alterou"] = audit["predicao_original"].ne(audit["predicao_lookup"])
    return output, audit


def write_submission_with_exact_match_overrides(
    base_submission_path: str | Path,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_path: str | Path,
    *,
    audit_path: str | Path | None = None,
) -> Path:
    """Gera submissao aplicando lookup por duplicata exata sobre um CSV base."""

    base_submission = pd.read_csv(base_submission_path)
    submission, audit = apply_exact_match_overrides(base_submission, train_df, test_df)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(path, index=False)
    if audit_path is not None:
        audit_output = Path(audit_path)
        audit_output.parent.mkdir(parents=True, exist_ok=True)
        audit.to_csv(audit_output, index=False)
    return path


def evaluate_transformer_ensemble_on_validation(
    train_df: pd.DataFrame,
    checkpoint_paths: Iterable[str | Path],
    weights: Iterable[float],
    *,
    class_bias: Iterable[float] | None = None,
    split_random_state: int = 42,
    tokenizer_name: str = "neuralmind/bert-base-portuguese-cased",
    max_length: int = 384,
    max_lengths: Iterable[int] | None = None,
    text_strategy: str = "head",
    text_strategies: Iterable[str] | None = None,
    batch_size: int = 16,
    show_progress: bool = True,
) -> dict[str, object]:
    """Avalia ensemble Transformer no mesmo holdout agrupado usado nos experimentos."""

    labeled = labeled_subset(train_df)
    _, validation_idx = grouped_holdout(labeled, random_state=split_random_state)
    validation_frame = labeled.loc[validation_idx].reset_index(drop=True)
    y_true = validation_frame["Category"].to_numpy()
    logits = predict_transformer_logits_ensemble(
        checkpoint_paths,
        weights,
        validation_frame["Body"],
        class_bias=class_bias,
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        max_lengths=max_lengths,
        text_strategy=text_strategy,
        text_strategies=text_strategies,
        batch_size=batch_size,
        show_progress=show_progress,
    )
    y_pred = logits.argmax(axis=1)
    return {
        "name": "bertimbau_ensemble_2seeds_calibrado",
        "validation_frame": validation_frame,
        "y_true": y_true,
        "y_pred": y_pred,
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "acuracia": accuracy_score(y_true, y_pred),
    }


def fit_candidate(model_name: str, train_df: pd.DataFrame) -> Pipeline:
    """Treina um candidato no conjunto rotulado completo."""

    builders = candidate_builders()
    if model_name not in builders:
        raise KeyError(f"Modelo desconhecido: {model_name}. Opcoes: {sorted(builders)}")

    labeled = labeled_subset(train_df)
    estimator = builders[model_name]()
    estimator.fit(labeled["Body"], labeled["Category"])
    return estimator


def predict_submission(model: Pipeline, test_df: pd.DataFrame) -> pd.DataFrame:
    """Gera DataFrame no formato esperado pelo Kaggle."""

    predictions = model.predict(test_df["Body"])
    submission = test_df[["Id"]].copy()
    submission["Category"] = predictions.astype(int)
    return submission


def save_model(model: Pipeline, path: str | Path) -> Path:
    """Persiste o modelo treinado para inspecao posterior."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    return output_path


def write_submission(model: Pipeline, test_df: pd.DataFrame, path: str | Path) -> Path:
    """Escreve o CSV final de submissao."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predict_submission(model, test_df).to_csv(output_path, index=False)
    return output_path


def write_all_candidate_submissions(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path = "outputs/submissions",
    *,
    model_names: Iterable[str] | None = None,
    save_models: bool = True,
    model_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Retreina cada candidato classico no treino completo e salva uma submissao por modelo."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model_output_path = Path(model_dir) if model_dir is not None else output_path / "modelos"
    if save_models:
        model_output_path.mkdir(parents=True, exist_ok=True)

    names = list(model_names) if model_names is not None else list(candidate_builders())
    rows = []
    for name in names:
        start = time.perf_counter()
        model = fit_candidate(name, train_df)
        submission_path = write_submission(model, test_df, output_path / f"{name}.csv")
        model_path = None
        if save_models:
            model_path = save_model(model, model_output_path / f"{name}.joblib")
        rows.append(
            {
                "modelo": name,
                "submission": str(submission_path),
                "modelo_salvo": str(model_path) if model_path is not None else "",
                "segundos_treino_total": round(time.perf_counter() - start, 2),
            }
        )
    return pd.DataFrame(rows)


def write_torch_submission(payload: dict[str, object], test_df: pd.DataFrame, path: str | Path) -> Path:
    """Salva submissao de um modelo PyTorch ja treinado, idealmente em todos os dados."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission = test_df[["Id"]].copy()
    submission["Category"] = predict_torch_text_classifier(payload, test_df["Body"]).astype(int)
    submission.to_csv(output_path, index=False)
    return output_path


def write_transformer_submission(
    payload: dict[str, object],
    test_df: pd.DataFrame,
    path: str | Path,
    *,
    batch_size: int = 16,
) -> Path:
    """Salva submissao de um Transformer ja treinado, idealmente em todos os dados."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission = test_df[["Id"]].copy()
    submission["Category"] = predict_transformer_classifier(payload, test_df["Body"], batch_size=batch_size).astype(int)
    submission.to_csv(output_path, index=False)
    return output_path
