"""Re-score the test loans with the saved model and check the result against the reported metrics."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from src.data.cohort import load_cohort  # noqa: E402
from src.evaluation.metrics import evaluate  # noqa: E402
from src.features.schema import MODEL_INPUTS  # noqa: E402
from src.inference.predictor import Predictor  # noqa: E402
from src.utils.config import ARTIFACTS  # noqa: E402


def main() -> int:
    p, d, ok, rows = Predictor.load(), load_cohort(), True, []
    saved = json.loads((ARTIFACTS / "metrics" / "model_comparison.json").read_text(encoding="utf-8"))[p.name]
    for s in ("valid", "test", "oot36"):
        g = d[d["split"] == s]
        e = evaluate(g["target"], p.predict_pd(g[MODEL_INPUTS]), saved[s]["threshold"])
        for k in ("roc_auc", "pr_auc", "brier", "log_loss", "ks", "ece"):
            same = abs(e[k] - saved[s][k]) < 1e-6
            ok &= same
            rows.append((s, k, round(saved[s][k], 5), round(e[k], 5), "match" if same else "DIFFERENT"))
    print(p.version)
    print(pd.DataFrame(rows, columns=["window", "metric", "reported", "recomputed", "result"]).to_string(index=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
