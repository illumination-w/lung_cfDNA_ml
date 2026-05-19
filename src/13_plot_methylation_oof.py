from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score

PRED_PATH = Path("outputs/methylation/methylation_oof_predictions.csv")
OUT_DIR = Path("outputs/methylation")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_csv(PRED_PATH)

    y = df["label"].astype(int)
    pred = df["P_methylation"]

    auc = roc_auc_score(y, pred)
    auprc = average_precision_score(y, pred)

    fpr, tpr, _ = roc_curve(y, pred)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"Methylation AUC={auc:.3f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Methylation OOF ROC")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "methylation_oof_roc.png", dpi=150)
    plt.close()

    with open(OUT_DIR / "methylation_oof_metrics.txt", "w") as f:
        f.write(f"AUC={auc:.4f}\n")
        f.write(f"AUPRC={auprc:.4f}\n")

    print(f"AUC={auc:.4f}")
    print(f"AUPRC={auprc:.4f}")
    print(f"保存: {OUT_DIR / 'methylation_oof_roc.png'}")


if __name__ == "__main__":
    main()