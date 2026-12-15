"""Tune, train, calibrate and compare the six models, then save the selected one."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ingest  # noqa: E402
from src.finance import engine  # noqa: E402
from src.models import train  # noqa: E402

if __name__ == "__main__":
    con = ingest.connect(read_only=True)
    engine.EMPIRICAL_PATH.write_text(json.dumps(engine.estimate_from_repayments(con), indent=2), encoding="utf-8")
    con.close()
    print(json.dumps(train.run(), indent=1, default=float))
