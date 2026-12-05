"""Collect everything the Hugging Face Space needs into one folder, for upload through the website.

    python webapp/build_space.py            # -> dist/space/

Then on the Space page: Files -> "+ Contribute" -> "Upload files", drag in the *contents* of dist/space/
(app.py, README.md, requirements.txt, packages.txt and the alpr/ and weights/ folders), and commit.

Trained weights that exist in weights/ are included, so the Space needs no WEIGHTS_REPO variable.
(For automated deploys without weights in the Space, use webapp/deploy.py instead.)
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from alpr.weights import FILES  # noqa: E402

OUT = ROOT / "dist" / "space"


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "alpr").mkdir(parents=True)
    for name in ("app.py", "requirements.txt", "packages.txt", "README.md"):
        shutil.copy2(ROOT / "webapp" / name, OUT / name)
    for p in (ROOT / "alpr").glob("*.py"):
        shutil.copy2(p, OUT / "alpr" / p.name)

    weights, missing = ROOT / "weights", []
    (OUT / "weights").mkdir()
    for key, name in FILES.items():
        src = weights / name
        if src.is_dir():
            shutil.copytree(src, OUT / "weights" / name)
        elif src.exists():
            shutil.copy2(src, OUT / "weights" / name)
        else:
            missing.append(name)
    if (weights / "metrics.json").exists():
        shutil.copy2(weights / "metrics.json", OUT / "weights" / "metrics.json")

    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"Space folder ready: {OUT}  ({size:.0f} MB)")
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print("  ", f.relative_to(OUT).as_posix())
    if missing:
        print("Not trained yet (the app will show these as unavailable):", ", ".join(missing))


if __name__ == "__main__":
    main()
