"""Reproduce the final experiment suite using the original datasets."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TASKS = {
    "sweep": ("compression_sweep", "compression_sweep", []),
    "full": ("full_field", "full_field_100", []),
    "precision100": ("precision", "precision_100", ["--points", "100"]),
    "precision25": ("precision", "precision_25", ["--points", "25"]),
}

def verify_data():
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    expected = {row["path"] for row in manifest}
    actual = {p.relative_to(ROOT).as_posix() for p in (ROOT / "data").rglob("*")
              if p.is_file() and p.suffix.lower() == ".nhf"}
    if actual != expected:
        raise SystemExit(f"NHF file mismatch: missing={expected-actual}, extra={actual-expected}")
    for row in manifest:
        p = ROOT / row["path"]
        if p.stat().st_size != row["bytes"]:
            raise SystemExit("Data size mismatch: " + row["path"])
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != row["sha256"]:
            raise SystemExit("Data checksum mismatch: " + row["path"])
    print("All nine original inputs verified.", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["verify", "all", *TASKS])
    parser.add_argument("--out", type=Path, default=ROOT / "reproduced")
    args = parser.parse_args()
    verify_data()
    if args.stage == "verify":
        return
    stages = list(TASKS) if args.stage == "all" else [args.stage]
    for stage in stages:
        module, name, extra = TASKS[stage]
        out = args.out.resolve() / name
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"Choose a new output directory; {out} is not empty")
        subprocess.run([sys.executable, "-m", "afm_reconstruction." + module,
                        "--out", str(out), *extra], cwd=ROOT, check=True)
        s = json.loads((out / "summary.json").read_text())
        if s["status"] != "OK":
            raise SystemExit(f"{stage} did not complete successfully: {s}")
        print(stage, s, flush=True)

if __name__ == "__main__":
    main()
