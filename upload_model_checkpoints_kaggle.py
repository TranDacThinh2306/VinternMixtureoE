import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def run_command(command):
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)


def slugify(text):
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return slug or "model-checkpoints"


def get_kaggle_username():
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        raise FileNotFoundError(
            "Cannot find ~/.kaggle/kaggle.json. Please configure Kaggle API credentials first."
        )

    data = json.loads(kaggle_json.read_text(encoding="utf-8"))
    username = data.get("username")
    if not username:
        raise ValueError("Kaggle username is missing in kaggle.json")
    return username


def dataset_exists(dataset_id):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kaggle.rest import ApiException

    api = KaggleApi()
    api.authenticate()

    try:
        api.dataset_view(dataset_id)
        return True
    except ApiException as exc:
        if getattr(exc, "status", None) == 404:
            return False
        raise


def write_metadata_file(dataset_dir, dataset_id, title, license_name):
    metadata = {
        "title": title,
        "id": dataset_id,
        "licenses": [{"name": license_name}],
    }
    metadata_path = Path(dataset_dir) / "dataset-metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Metadata written: {metadata_path}")


def create_or_version_dataset(dataset_dir, dataset_id, notes, dir_mode, public):
    visibility = "public" if public else "private"

    if dataset_exists(dataset_id):
        cmd = [
            "kaggle",
            "datasets",
            "version",
            "-p",
            str(dataset_dir),
            "-m",
            notes,
            "--dir-mode",
            dir_mode,
        ]
        run_command(cmd)
        print(f"Uploaded new version to existing dataset: {dataset_id}")
    else:
        cmd = [
            "kaggle",
            "datasets",
            "create",
            "-p",
            str(dataset_dir),
            "--dir-mode",
            dir_mode,
            "-r",
            visibility,
        ]
        run_command(cmd)
        print(f"Created new dataset: {dataset_id}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Upload model checkpoints folder to Kaggle Dataset."
    )
    parser.add_argument(
        "--checkpoint-dir",
        required=True,
        help="Folder containing model checkpoints to upload.",
    )
    parser.add_argument(
        "--dataset-id",
        default=None,
        help="Kaggle dataset id in format username/dataset-slug.",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Dataset title. Required if dataset is created for the first time.",
    )
    parser.add_argument(
        "--license-name",
        default="CC0-1.0",
        help="License name for dataset-metadata.json (default: CC0-1.0).",
    )
    parser.add_argument(
        "--version-notes",
        default=f"Upload checkpoints at {datetime.now().isoformat(timespec='seconds')}",
        help="Version notes when pushing a new dataset version.",
    )
    parser.add_argument(
        "--dir-mode",
        choices=["skip", "zip", "tar"],
        default="tar",
        help="How Kaggle packages the directory (default: tar).",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create dataset as public (default is private).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if shutil.which("kaggle") is None:
        raise RuntimeError("Kaggle CLI not found. Install with: pip install kaggle")

    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
    if not checkpoint_dir.exists() or not checkpoint_dir.is_dir():
        raise NotADirectoryError(f"Checkpoint directory does not exist: {checkpoint_dir}")

    dataset_id = args.dataset_id
    if not dataset_id:
        username = get_kaggle_username()
        slug = slugify(checkpoint_dir.name)
        dataset_id = f"{username}/{slug}"

    title = args.title if args.title else checkpoint_dir.name

    write_metadata_file(
        dataset_dir=checkpoint_dir,
        dataset_id=dataset_id,
        title=title,
        license_name=args.license_name,
    )

    create_or_version_dataset(
        dataset_dir=checkpoint_dir,
        dataset_id=dataset_id,
        notes=args.version_notes,
        dir_mode=args.dir_mode,
        public=args.public,
    )

    print("Done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
