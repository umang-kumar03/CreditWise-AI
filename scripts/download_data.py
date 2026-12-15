"""Download the Lending Club data.

python scripts/download_data.py                  kagglehub, then the Kaggle CLI
python scripts/download_data.py --method mirrors  verified public Git extracts, no Kaggle account needed
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import acquire  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["auto", "kagglehub", "kaggle-cli", "mirrors", "manual"], default="auto")
    m = ap.parse_args().method
    if m == "manual":
        print(acquire.MANUAL)
        return 0
    if m == "mirrors":
        acquire.download_mirrors()
        print("Next: python scripts/prepare_data.py --source mirrors")
        return 0
    path = acquire.find_kaggle_file()
    methods = {"kagglehub": acquire.download_kagglehub, "kaggle-cli": acquire.download_kaggle_cli}
    for name in ([m] if m != "auto" else list(methods)):
        if path:
            break
        try:
            path = methods[name]()
        except Exception as e:  # report each failed route, then try the next
            print(f"{name} did not work: {type(e).__name__}: {e}")
    if not path:
        print("\n" + acquire.MANUAL + "\n\nNo Kaggle account? Use --method mirrors")
        return 1
    info = acquire.verify_kaggle_file(path)
    print(info)
    if info["matches_expected"] is False:
        print("Warning: SHA-256 differs from the recorded version. Check the download or the dataset version.")
    print("Next: python scripts/prepare_data.py --source kaggle")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
