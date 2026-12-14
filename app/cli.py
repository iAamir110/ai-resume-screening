"""
Command-line interface for the AI Resume Screening platform.

Usage:
    python -m app.cli preprocess          # run the data preprocessing pipeline
    python -m app.cli train               # train and save the ML model
    python -m app.cli serve               # start the FastAPI server
    python -m app.cli score --resume FILE --job FILE   # score a single resume
    python -m app.cli batch --dir DIR --job FILE       # score all resumes in a directory
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


def cmd_preprocess(_args: argparse.Namespace) -> None:
    from app.ml.enrichment import build_enrichment_lookup
    from app.ml.preprocessing import run_pipeline

    splits = run_pipeline(save=True)
    print(f"Train rows: {len(splits.X_train)}")
    print(f"Validation rows: {len(splits.X_val)}")
    print(f"Test rows: {len(splits.X_test)}")
    print("Processed data written to data/processed/")

    enrichment = build_enrichment_lookup(save=True)
    print(f"Enrichment lookup: {len(enrichment['skills_vocabulary'])} skills, "
          f"{len(enrichment['job_role_taxonomy'])} job-role mappings, "
          f"{len(enrichment['education_taxonomy'])} education mappings")


def cmd_enrich(_args: argparse.Namespace) -> None:
    from app.ml.enrichment import build_enrichment_lookup

    enrichment = build_enrichment_lookup(save=True)
    print(f"skills_vocabulary: {len(enrichment['skills_vocabulary'])} entries")
    print(f"job_role_taxonomy: {len(enrichment['job_role_taxonomy'])} entries")
    print(f"education_taxonomy: {len(enrichment['education_taxonomy'])} entries")
    print("Enrichment lookup written to data/processed/enrichment_lookup.json")


def cmd_train(_args: argparse.Namespace) -> None:
    from app.ml.train import train

    report = train(save=True)
    print(json.dumps(report["test_metrics"], indent=2))
    print(f"\nSelected model: {report['model_family']}")
    print("Model artifact saved to model/artifacts/resume_screening_model.joblib")


def cmd_evaluate(_args: argparse.Namespace) -> None:
    from app.ml.evaluate import evaluate, render_markdown_report, OUTPUT_JSON, OUTPUT_MD
    from app.config.settings import REPORTS_DIR
    import json as _json

    report = evaluate()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        _json.dump(report, f, indent=2, default=str)
    print(f"JSON report written to: {OUTPUT_JSON}")

    md = render_markdown_report(report)
    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"Markdown report written to: {OUTPUT_MD}")

    clf = report["classification_metrics"]
    print(f"\nTest set | Acc={clf['accuracy']:.4f} Prec={clf['precision']:.4f} Rec={clf['recall']:.4f} F1={clf['f1']:.4f} ROC-AUC={clf['roc_auc']:.4f}")
    k = report["k_values_evaluated"][0]
    for name, m in report["ranking_metrics"].items():
        print(f"  [{name}] P@{k}={m[f'precision_at_{k}']:.4f}  R@{k}={m[f'recall_at_{k}']:.4f}  NDCG@{k}={m[f'ndcg_at_{k}']:.4f}  MRR={m['mrr']:.4f}")


def cmd_audit_fairness(_args: argparse.Namespace) -> None:
    from app.ml.fairness import generate_fairness_report, FAIRNESS_REPORT_MD, FAIRNESS_REPORT_JSON

    report = generate_fairness_report()
    print(f"Fairness report written to: {FAIRNESS_REPORT_MD}")
    print(f"Fairness JSON written to: {FAIRNESS_REPORT_JSON}")
    cf = report["counterfactual_invariance_audit"]
    print(f"\nCounterfactual Invariance: {cf['conclusion']}")
    print(f"Score Spread across demographic variants: {cf['score_spread']} pts")



def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=args.host or settings.host,
        port=args.port or settings.port,
        reload=args.reload,
    )


def cmd_score(args: argparse.Namespace) -> None:
    from app.core.matcher import match_score
    from app.core.parser import extract_text
    from app.core.scorer import final_score

    resume_text = extract_text(args.resume)
    job_text = Path(args.job).read_text(encoding="utf-8")

    sem, kw, lr = match_score(resume_text, job_text)
    result = final_score(sem, kw, lr, resume_text=resume_text, job_description=job_text)

    print(json.dumps({
        "candidate": Path(args.resume).name,
        "final_score": result["final_score"],
        "nlp_score": result["nlp_score"],
        "ml_hire_probability": result["ml_hire_probability"],
        "semantic_similarity": round(sem, 3),
        "keyword_ratio": round(kw, 3),
        "explanation": result["explanation"],
    }, indent=2))


def cmd_batch(args: argparse.Namespace) -> None:
    from app.core.matcher import match_score
    from app.core.parser import extract_text
    from app.core.ranker import rank_candidates
    from app.core.scorer import final_score
    from app.utils.exporter import export_csv

    job_text = Path(args.job).read_text(encoding="utf-8")
    resume_dir = Path(args.dir)

    results = []
    for path in sorted(resume_dir.iterdir()):
        if path.suffix.lower() not in settings.allowed_extensions:
            continue
        resume_text = extract_text(path)
        sem, kw, lr = match_score(resume_text, job_text)
        score_result = final_score(sem, kw, lr, resume_text=resume_text, job_description=job_text)
        results.append({
            "name": path.name,
            "score": round(score_result["final_score"], 1),
            "semantic_sim": round(sem, 3),
            "keyword_ratio": round(kw, 3),
            "length_ratio": round(lr, 3),
            "ml_hire_probability": score_result["ml_hire_probability"],
        })

    ranked = rank_candidates(results)

    output_path = Path(args.output) if args.output else Path("batch_results.csv")
    export_csv(ranked, str(output_path))

    for r in ranked:
        print(f"#{r['rank']:>2}  {r['name']:<40} score={r['score']:>5.1f}  grade={r['grade']}")

    print(f"\nResults written to {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI Resume Screening Platform CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("preprocess", help="Run the data preprocessing pipeline (includes enrichment)").set_defaults(func=cmd_preprocess)

    sub.add_parser("enrich", help="Mine auxiliary datasets into the enrichment lookup").set_defaults(func=cmd_enrich)

    sub.add_parser("train", help="Train and save the ML model").set_defaults(func=cmd_train)

    sub.add_parser("evaluate", help="Evaluate the trained model and generate full metrics report").set_defaults(func=cmd_evaluate)

    sub.add_parser("audit-fairness", help="Run fairness audit: dataset demographics + counterfactual invariance").set_defaults(func=cmd_audit_fairness)

    serve_p = sub.add_parser("serve", help="Start the FastAPI server")
    serve_p.add_argument("--host", default=None)
    serve_p.add_argument("--port", type=int, default=None)
    serve_p.add_argument("--reload", action="store_true")
    serve_p.set_defaults(func=cmd_serve)

    score_p = sub.add_parser("score", help="Score a single resume against a job description")
    score_p.add_argument("--resume", required=True, help="Path to resume file (.pdf/.docx/.txt)")
    score_p.add_argument("--job", required=True, help="Path to a text file containing the job description")
    score_p.set_defaults(func=cmd_score)

    batch_p = sub.add_parser("batch", help="Score all resumes in a directory")
    batch_p.add_argument("--dir", required=True, help="Directory containing resume files")
    batch_p.add_argument("--job", required=True, help="Path to a text file containing the job description")
    batch_p.add_argument("--output", default=None, help="Output CSV path (default: batch_results.csv)")
    batch_p.set_defaults(func=cmd_batch)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
