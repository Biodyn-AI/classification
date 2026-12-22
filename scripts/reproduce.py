"""Verify the study snapshot and replay its CPU analyses in a temporary directory."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "direction_a"
OUTPUT = ROOT / "build"


def verify():
    files = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in files:
        expected, relative = line.split("  ", 1)
        path = ROOT / relative
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Missing file or checksum mismatch in {relative}")
    print(f"Verified {len(files)} study files.", flush=True)


def run(folder, script, *args):
    print("Running", script, *args, flush=True)
    subprocess.run([sys.executable, "-B", script, *args], cwd=folder, check=True)


def check_tables(folder, original):
    import pandas as pd

    tables = [f for f in original.glob("*.csv") if f.name != "operating.csv"]
    for csv in tables:
        # Preserve text, row order and missingness. Allow last-place numeric drift.
        pd.testing.assert_frame_equal(
            pd.read_csv(folder / csv.name), pd.read_csv(csv),
            atol=2e-8, rtol=0, obj=csv.name,
        )
    print(f"Matched {len(tables)} tables in {folder.name}.", flush=True)


def replay(work):
    shutil.copytree(STUDY, work)
    many = work / "incomplete/many"
    paa = work / "paa"
    os.environ["PYTHONPATH"] = str(many)
    for folder in (paa, paa / "experiment", many):
        run(folder, "-m", "pytest", "-q", "-p", "no:cacheprovider",
            *sorted(f.name for f in folder.glob("*_checks.py")))

    # Keep only the archived threshold diagnostic, which is an input to its summary.
    # A missing output must fail even when the checkout includes the reference CSV.
    for folder in (many, paa, paa / "experiment"):
        for table in folder.glob("*.csv"):
            if table.name != "operating.csv":
                table.unlink()
    run(many, "statistics_many.py", *sorted(f.name for f in many.glob("main*.npz")),
        "hard20.npz", "prior20.npz", "dino20.npz")
    run(many, "overview.py")
    run(many, "operating_summary.py")
    run(many, "purchases.py", *sorted(f.name for f in many.glob("buy_*.npz")))
    run(many, "savings_results.py", *sorted(f.name for f in many.glob("save_*.npz")))
    run(many, "cpu_choices.py", "report")
    run(many, "open_summary.py")
    for script in ("budgets.py", "pool_risk.py", "evidence.py", "robustness.py",
                   "review_analysis.py", "experiment/overlap.py", "plots.py"):
        run(paa, script)
    for folder in (many, paa, paa / "experiment"):
        original = STUDY / folder.relative_to(work)
        check_tables(folder, original)
        target = OUTPUT / folder.name
        target.mkdir(parents=True, exist_ok=True)
        for ref in original.glob("*.csv"):
            if ref.name != "operating.csv":
                shutil.copyfile(folder / ref.name, target / ref.name)
    (OUTPUT / "figures").mkdir(exist_ok=True)
    for index in (1, 2, 3):
        for ext in ("eps", "pdf"):
            name = f"Fig{index}.{ext}"
            shutil.copyfile(paa / "figures" / name, OUTPUT / "figures" / name)
    print(f"Reproduced tables and figures in {OUTPUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check SHA-256 without scientific dependencies.")
    options = parser.parse_args()
    verify()
    if not options.verify_only:
        for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = "1"
        with tempfile.TemporaryDirectory() as scratch:
            replay(Path(scratch) / "direction_a")
