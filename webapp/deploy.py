"""Push the web app to a Hugging Face Space (code only; weights come from WEIGHTS_REPO).

    python webapp/deploy.py your-user/Automatic-Malaysia-Car-License-Plate-Detection-and-Recognition

Uploads webapp/{app.py, requirements.txt, packages.txt, README.md} and the alpr/ package to the Space root.
"""
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parent.parent


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    space = sys.argv[1]
    files = {f"{n}": ROOT / "webapp" / n for n in ("app.py", "requirements.txt", "packages.txt", "README.md")}
    files.update({f"alpr/{p.name}": p for p in (ROOT / "alpr").glob("*.py")})
    ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(v)) for k, v in files.items()]
    HfApi().create_commit(space, operations=ops, repo_type="space", commit_message="Deploy web app")
    print(f"Deployed {len(ops)} files -> https://huggingface.co/spaces/{space}")


if __name__ == "__main__":
    main()
