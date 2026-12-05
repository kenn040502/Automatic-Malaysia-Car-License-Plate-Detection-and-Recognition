"""Upload the trained weights + metrics to a Hugging Face model repo for the web app.

    python -c "from huggingface_hub import login; login()"   # once, with a WRITE token
    python training/upload_weights.py [--repo your-user/malaysia-alpr-weights] [--private]

The Streamlit app reads WEIGHTS_REPO (default Ken2124/malaysia-alpr-weights).
"""
import argparse

from common import WEIGHTS
from alpr.weights import FILES


def main():
    from huggingface_hub import HfApi

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", help="default: <your-user>/malaysia-alpr-weights")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    api = HfApi()
    repo = args.repo or f"{api.whoami()['name']}/malaysia-alpr-weights"
    api.create_repo(repo, repo_type="model", private=args.private, exist_ok=True)
    names = [n for n in list(FILES.values()) + ["metrics.json"] if (WEIGHTS / n).exists()]
    if not names:
        raise SystemExit(f"Nothing to upload in {WEIGHTS}")
    api.upload_folder(repo_id=repo, folder_path=str(WEIGHTS), allow_patterns=[p for n in names for p in (n, f"{n}/*")],
                      commit_message="Upload trained ALPR weights")
    print(f"Uploaded {names} -> https://huggingface.co/{repo}\nThe app finds it via WEIGHTS_REPO={repo} (default: Ken2124/malaysia-alpr-weights)")


if __name__ == "__main__":
    main()
