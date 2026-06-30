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

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analise_exploratoria import load_datasets, save_eda_artifacts
from scripts.analise_resultados import save_validation_artifacts
from scripts.experimentos import (
    evaluate_candidates,
    fit_candidate,
    save_model,
    write_transformer_ensemble_submission,
    write_all_candidate_submissions,
    write_submission,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline rapido de classificacao juridica.")
    parser.add_argument("--train", type=Path, default=Path("../train.csv"), help="CSV de treino.")
    parser.add_argument("--test", type=Path, default=Path("../test.csv"), help="CSV de teste.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Diretorio de saida.")
    parser.add_argument("--seed", type=int, default=42, help="Semente da validacao.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df = load_datasets(args.train, args.test)
    save_eda_artifacts(train_df, test_df, args.output_dir / "analise_exploratoria")

    results, best_payload = evaluate_candidates(train_df, random_state=args.seed)
    results.to_csv(args.output_dir / "resultados_experimentos.csv", index=False)
    save_validation_artifacts(best_payload, args.output_dir / "analise_resultados")

    final_model = fit_candidate(best_payload["name"], train_df)
    model_path = save_model(final_model, args.output_dir / "modelo_final_rapido.joblib")
    submission_path = write_submission(final_model, test_df, args.output_dir / "submissions" / "melhor_modelo_rapido.csv")
    submissions = write_all_candidate_submissions(train_df, test_df, args.output_dir / "submissions")

    ensemble_checkpoints = [
        args.output_dir / "transformer_bertimbau_final" / "checkpoint-7656",
        args.output_dir / "transformer_bertimbau_final_seed7" / "checkpoint-7656",
    ]
    if all(path.exists() for path in ensemble_checkpoints):
        submission_path = write_transformer_ensemble_submission(
            ensemble_checkpoints,
            [0.25, 0.75],
            test_df,
            args.output_dir / "submissions" / "bertimbau_ensemble_2seeds_calibrado.csv",
            class_bias=[-1.6, -0.55, -1.5, 0.0, -2.85],
            max_length=384,
            batch_size=16,
        )

    final_submission_path = write_submission(final_model, test_df, args.output_dir / "submission_modelo_rapido.csv")
    final_submission_path.write_text(submission_path.read_text(encoding="utf-8"), encoding="utf-8")
    final_submission_path.replace(args.output_dir / "submission.csv")

    print("Experimentos concluidos:")
    print(results.to_string(index=False))
    print("\nSubmissoes por modelo:")
    print(submissions.to_string(index=False))
    print(f"\nMelhor modelo por F1 macro: {best_payload['name']}")
    print(f"Modelo rapido salvo em: {model_path}")
    print(f"Submissao final salva em: {args.output_dir / 'submission.csv'}")


if __name__ == "__main__":
    main()
