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
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.experimentos import predict_transformer_logits_ensemble


CACHE_DIR = Path("outputs/analise_resultados/cache_logits")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("../train.csv"))
    parser.add_argument("--test", type=Path, default=Path("../test.csv"))
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def generate(
    frame: pd.DataFrame,
    checkpoint: Path,
    output: Path,
    batch_size: int,
) -> None:
    if output.exists():
        cached = np.load(output)
        if len(cached["ids"]) == len(frame):
            print(f"[neighbor-bert] cache existente: {output}")
            return
    print(f"[neighbor-bert] {checkpoint} -> {output}; paginas={len(frame)}")
    logits = predict_transformer_logits_ensemble(
        [checkpoint],
        [1.0],
        frame["Body"].astype(str),
        max_length=512,
        text_strategy="head_tail",
        batch_size=batch_size,
        show_progress=True,
    )
    np.savez_compressed(
        output,
        ids=frame["Id"].astype(np.int64).to_numpy(),
        logits=np.asarray(logits, dtype=np.float32),
    )


def main() -> None:
    args = parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(args.train)[["Id", "Body"]].drop_duplicates("Id")
    test_df = pd.read_csv(args.test)[["Id", "Body"]].drop_duplicates("Id")
    full_df = (
        pd.concat(
            [train_df, test_df],
            ignore_index=True,
        )
        .drop_duplicates("Id")
        .reset_index(drop=True)
    )
    generate(
        train_df.reset_index(drop=True),
        Path("outputs/transformer_bertimbau_head_tail_validacao/checkpoint-5500"),
        CACHE_DIR / "neighbor_bert_headtail_strict_train.npz",
        args.batch_size,
    )
    generate(
        test_df.reset_index(drop=True),
        Path("outputs/transformer_bertimbau_head_tail_validacao/checkpoint-5500"),
        CACHE_DIR / "neighbor_bert_headtail_strict_test.npz",
        args.batch_size,
    )
    generate(
        full_df,
        Path("outputs/transformer_bertimbau_head_tail_final/checkpoint-7656"),
        CACHE_DIR / "neighbor_bert_headtail_final_all.npz",
        args.batch_size,
    )


if __name__ == "__main__":
    main()
