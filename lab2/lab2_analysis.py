"""ЛР2: аналіз порога, перевірки, оцінка test та аналіз помилок.

Запуск:
    uv run python lab2_analysis.py --saved results --out analysis
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    roc_auc_score,
)

from lab2_starter import load_predictions


def confusion_cost(y: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[int, int, int, int, int]:
    """Повертає TP, FP, FN, TN, C для правила score >= threshold."""
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    pred = scores >= threshold
    tp = int(np.count_nonzero((pred == 1) & (y == 1)))
    fp = int(np.count_nonzero((pred == 1) & (y == 0)))
    fn = int(np.count_nonzero((pred == 0) & (y == 1)))
    tn = int(np.count_nonzero((pred == 0) & (y == 0)))
    return tp, fp, fn, tn, 10 * fn + fp


def threshold_table_fast(y: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """Усі унікальні пороги та +inf за O(n log n), з обробкою однакових оцінок."""
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if len(y) != len(scores) or len(y) == 0:
        raise ValueError("y та scores мають бути непорожніми масивами однакової довжини.")
    if not np.isfinite(scores).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Очікуються скінченні оцінки та мітки 0/1.")

    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y[order]

    # Префіксні суми: кількість позитивних і негативних міток серед score < t.
    prefix_pos = np.concatenate(([0], np.cumsum(y_sorted == 1)))
    prefix_neg = np.concatenate(([0], np.cumsum(y_sorted == 0)))

    thresholds = np.append(np.unique(scores), np.inf)
    below = np.searchsorted(s_sorted, thresholds, side="left")
    fn = prefix_pos[below].astype(np.int64)
    tn = prefix_neg[below].astype(np.int64)
    total_pos = int(np.count_nonzero(y == 1))
    total_neg = len(y) - total_pos
    tp = total_pos - fn
    fp = total_neg - tn
    cost = 10 * fn + fp

    return pd.DataFrame({
        "threshold": thresholds,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "C": cost,
    })


def choose_threshold(table: pd.DataFrame) -> float:
    """Мінімальна вартість; за нічиєї обирається найбільший поріг."""
    min_cost = table["C"].min()
    return float(table.loc[table["C"] == min_cost, "threshold"].max())


def threshold_table_brute(y: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """Незалежна повільна перевірка: пряме застосування правила для кожного порога."""
    thresholds = np.append(np.unique(scores), np.inf)
    rows = []
    for threshold in thresholds:
        tp, fp, fn, tn, cost = confusion_cost(y, scores, float(threshold))
        rows.append({
            "threshold": float(threshold),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": cost,
        })
    return pd.DataFrame(rows)


def verify_search() -> None:
    """Перевірка швидкого алгоритму на наборах A, B, C з умови."""
    cases = {
        "A": (
            np.array([0.9, 0.7, 0.7, 0.4, 0.2, 0.1]),
            np.array([0, 1, 0, 1, 0, 0]),
        ),
        "B": (
            np.array([0.9, 0.6, 0.3]),
            np.array([0, 0, 0]),
        ),
        # 0.8 (позитив), одинадцять 0.5 (1 позитив + 10 негативів), 0.2 (негатив).
        "C": (
            np.array([0.8] + [0.5] * 11 + [0.2]),
            np.array([1, 1] + [0] * 11),
        ),
    }

    for name, (scores, y) in cases.items():
        fast = threshold_table_fast(y, scores)
        brute = threshold_table_brute(y, scores)
        pd.testing.assert_frame_equal(fast, brute, check_exact=True)
        fast_t = choose_threshold(fast)
        brute_t = choose_threshold(brute)
        assert fast_t == brute_t
        print(f"Перевірка {name}: OK; t*={fast_t}; C_min={fast['C'].min()}")


def save_validation_analysis(y: np.ndarray, scores: np.ndarray, out: Path) -> tuple[pd.DataFrame, float]:
    table = threshold_table_fast(y, scores)
    table.to_csv(out / "thresholds.csv", index=False)

    # ROC-AUC і дві криві — лише на validation.
    auc = float(roc_auc_score(y, scores))
    fig, ax = plt.subplots()
    PrecisionRecallDisplay.from_predictions(y, scores, ax=ax)
    ax.set_title("Precision–Recall (validation)")
    fig.tight_layout()
    fig.savefig(out / "pr_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots()
    RocCurveDisplay.from_predictions(y, scores, ax=ax)
    ax.set_title(f"ROC (validation), AUC={auc:.6f}")
    fig.tight_layout()
    fig.savefig(out / "roc_curve.png", dpi=160)
    plt.close(fig)

    threshold_star = choose_threshold(table)
    rows = []
    for label, threshold in (("Стандартний поріг", 0.5),
                             ("Мінімум вартості", threshold_star),
                             ("Усі негативні", np.inf)):
        tp, fp, fn, tn, cost = confusion_cost(y, scores, threshold)
        rows.append({
            "rule": label, "threshold": threshold,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": cost,
        })
    pd.DataFrame(rows).to_csv(out / "validation_summary.csv", index=False)
    print(f"Validation ROC-AUC: {auc:.6f}")
    print(f"Оптимальний поріг t*: {threshold_star:.12g}")
    print(pd.DataFrame(rows).to_string(index=False))
    return table, threshold_star


def evaluate_test(
    y: np.ndarray,
    scores: np.ndarray,
    amount: np.ndarray,
    row_ids: np.ndarray,
    threshold: float,
    out: Path,
) -> None:
    tp, fp, fn, tn, cost = confusion_cost(y, scores, threshold)
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    print("\nTest:")
    print(f"TP={tp}, FP={fp}, FN={fn}, TN={tn}, C={cost}")
    print(f"Precision={precision}, Recall={recall}")

    pred = scores >= threshold
    errors = []
    for error_type, mask in (("FP", pred & (y == 0)), ("FN", (~pred) & (y == 1))):
        positions = np.flatnonzero(mask)
        # «Перші» — за початковим номером рядка CSV.
        positions = positions[np.argsort(row_ids[positions])][:5]
        for i in positions:
            errors.append({
                "csv_row": int(row_ids[i]),
                "type": error_type,
                "label": int(y[i]),
                "score": float(scores[i]),
                "amount": float(amount[i]),
                "distance_from_threshold": float(abs(scores[i] - threshold)),
            })

    error_df = pd.DataFrame(errors, columns=[
        "csv_row", "type", "label", "score", "amount", "distance_from_threshold"
    ])
    error_df.to_csv(out / "errors.csv", index=False)
    print("\nПерші помилки за номером рядка CSV:")
    print(error_df.to_string(index=False))

    pd.DataFrame([{
        "threshold": threshold, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "C": cost, "precision": precision, "recall": recall,
    }]).to_csv(out / "test_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--saved", type=Path, required=True,
                        help="Тека results зі збереженими predictions.npz")
    parser.add_argument("--out", type=Path, default=Path("analysis"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # Перевірки виконуються до оцінювання test.
    verify_search()

    data = load_predictions(args.saved)
    y_val = data["validation_y"]
    s_val = data["validation_scores"]
    _, threshold_star = save_validation_analysis(y_val, s_val, args.out)

    evaluate_test(
        data["test_y"],
        data["test_scores"],
        data["test_amount"],
        data["test_row_ids"],
        threshold_star,
        args.out,
    )


if __name__ == "__main__":
    main()
