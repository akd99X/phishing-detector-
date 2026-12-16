import argparse
import json
import os
import sys

from database import export_csv, get_recent, get_stats, init_db, save_analysis
from model import predict, train
from preprocess import extract_features

REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports")


def cmd_init(args):
    init_db()
    print("Database ready.")


def cmd_train(args):
    print(f"Training {args.model} on {args.dataset} ...")
    metrics = train(args.dataset, args.model, args.max_features)
    print(json.dumps(metrics, indent=2))


def cmd_analyse(args):
    if args.file:
        with open(args.file, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    else:
        text = args.text
    label, proba = predict(text)
    feats = extract_features(text)
    analysis_id = save_analysis(text, label, proba, feats, source="cli")
    verdict = "PHISHING" if label == 1 else "LEGITIMATE"
    print(f"Result: {verdict}")
    print(f"Phishing probability: {proba:.4f}")
    print(f"Stored as analysis #{analysis_id}")
    print("Features:")
    for k, v in feats.items():
        print(f"  {k}: {v}")


def cmd_stats(args):
    s = get_stats()
    print(f"Total analyses: {s['total']}")
    print(f"Phishing:       {s['phishing']}")
    print(f"Legitimate:     {s['legitimate']}")


def cmd_history(args):
    rows = get_recent(args.limit)
    if not rows:
        print("No analyses stored yet.")
        return
    for r in rows:
        verdict = "PHISHING" if r["is_phishing"] else "LEGITIMATE"
        print(
            f"#{r['id']:>4}  {r['timestamp']}  {verdict:<10}  "
            f"p={r['probability']:.3f}  {r['text_preview'][:60]!r}"
        )


def cmd_report(args):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    out = os.path.join(REPORTS_DIR, "analyses_report.csv")
    n = export_csv(out)
    print(f"Exported {n} rows to {out}")


def build_parser():
    p = argparse.ArgumentParser(
        prog="phishing-detector",
        description="Phishing email detection system",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create the SQLite database")
    p_init.set_defaults(func=cmd_init)

    p_train = sub.add_parser("train", help="Train and save the model")
    p_train.add_argument("--dataset", default="data/raw/phishing_email.csv")
    p_train.add_argument("--model", default="logistic", choices=["logistic", "forest"])
    p_train.add_argument("--max-features", type=int, default=10000)
    p_train.set_defaults(func=cmd_train)

    p_an = sub.add_parser("analyse", help="Analyse an email")
    group = p_an.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Email text to analyse")
    group.add_argument("--file", help="Path to a .txt file containing the email")
    p_an.set_defaults(func=cmd_analyse)

    p_stats = sub.add_parser("stats", help="Show stored analysis statistics")
    p_stats.set_defaults(func=cmd_stats)

    p_hist = sub.add_parser("history", help="Show recent analyses")
    p_hist.add_argument("--limit", type=int, default=10)
    p_hist.set_defaults(func=cmd_history)

    p_rep = sub.add_parser("report", help="Export analyses to CSV")
    p_rep.set_defaults(func=cmd_report)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())