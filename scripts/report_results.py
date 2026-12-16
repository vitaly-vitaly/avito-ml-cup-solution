"""Export measured validation results, paired comparison, and learning curves."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Also works as `.venv/bin/python scripts/report_results.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avito.evaluate import evaluate


def report(runs, output):
    output.mkdir(parents=True, exist_ok=True)
    records = [(path, json.loads((path / "run.json").read_text())) for path in runs]
    lines = [
        "# Локальная валидация",
        "",
        "Все результаты ниже получены на полном официальном val. "
        "Число деревьев выбрано на этом же val, поэтому это оценка для разработки, а не "
        "независимая оценка финального test.",
        "",
        "| Модель | Признаки | Train: ленты | Итерации | NDCG | NDCG@10 | NDCG@30 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for path, rec in records:
        m = rec["metrics"]
        lines.append(
            f"| {path.name} | {len(rec['features'])} | {rec['train_feeds']:,} | {rec['best_iteration']} | "
            f"{m['ndcg']:.6f} | {m['ndcg_at_10']:.6f} | {m['ndcg_at_30']:.6f} |"
        )
        if (path / "learning_curve.json").exists():
            curve = json.loads((path / "learning_curve.json").read_text())["val"]["official_ndcg"]
            ax.plot(range(1, len(curve) + 1), curve, label=path.name)
            ax.scatter(rec["best_iteration"], m["ndcg"], s=25)
    ax.set(
        xlabel="Boosting iteration",
        ylabel="Official validation NDCG",
        title="Avito ML Cup 2026: full validation split",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)
    if len(records) >= 2:
        comparison = evaluate(runs[-1] / "val_predictions.parquet", runs[0] / "val_predictions.parquet")
        delta = comparison["paired_comparison"]
        interval = delta["approx_95pct_interval"]
        lines.extend(
            [
                "",
                f"Парный прирост {runs[-1].name} к {runs[0].name}: "
                f"**{delta['ndcg_delta']:+.6f} NDCG**; приближённый 95% интервал: "
                f"[{interval[0]:+.6f}, {interval[1]:+.6f}]. "
                "Интервал считается по разностям на одинаковых лентах; повторные пользователи "
                "и подбор параметров могут уменьшать его надёжность.",
            ]
        )
        (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    lines.extend(
        [
            "",
            "![Learning curves](learning_curves.png)",
            "",
            "Параметры, версии и fingerprint данных: `runs/<модель>/run.json`. "
            "Предсказания val: `runs/<модель>/val_predictions.parquet`. "
            "Официальный CatBoost здесь не переобучался: base — абляция LightGBM на его девяти признаках.",
        ]
    )
    (output / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("docs"))
    args = parser.parse_args()
    report(args.runs, args.output)
