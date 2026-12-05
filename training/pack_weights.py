"""Collect the trained weights into single files for a GitHub release (what the web app downloads).

    python training/pack_weights.py          # -> dist/weights-release/

Then on GitHub: repo page -> Releases -> "Draft a new release" -> tag `weights-v1` -> drag in every file
from dist/weights-release/ -> Publish release. The app downloads from
https://github.com/<owner>/<repo>/releases/download/weights-v1/<file>  (see alpr/weights.py, WEIGHTS_URL).

For new weights, either replace the files in that release or make `weights-v2` and set WEIGHTS_URL.
"""
import shutil

from common import ROOT, WEIGHTS
from alpr.weights import FILES, asset_name

OUT = ROOT / "dist" / "weights-release"


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    missing = []
    for key, name in FILES.items():
        src = WEIGHTS / name
        if not src.exists():
            missing.append(name)
        elif src.is_dir():  # release assets must be files: zip the folder (keeps the folder name inside)
            shutil.make_archive(str(OUT / name), "zip", root_dir=WEIGHTS, base_dir=name)
        else:
            shutil.copy2(src, OUT / asset_name(key))
    if (WEIGHTS / "metrics.json").exists():
        shutil.copy2(WEIGHTS / "metrics.json", OUT / "metrics.json")

    print(f"Upload these files to the GitHub release 'weights-v1':  {OUT}")
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name:22s} {f.stat().st_size / 1e6:7.1f} MB")
    if missing:
        print("Not trained yet:", ", ".join(missing))


if __name__ == "__main__":
    main()
