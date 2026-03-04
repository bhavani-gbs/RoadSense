import argparse
import os
import subprocess
import sys
import zipfile
from urllib.request import urlretrieve

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)

from utils.config import ensure_dir, load_yaml  # noqa: E402


def download(url: str, dest: str) -> str:
    ensure_dir(os.path.dirname(dest))
    if os.path.exists(dest):
        return dest
    tmp = dest + ".tmp"
    urlretrieve(url, tmp)
    os.rename(tmp, dest)
    return dest


def unzip(path: str, dest_dir: str) -> None:
    with zipfile.ZipFile(path, "r") as zf:
        zf.extractall(dest_dir)


def download_kaggle(slug: str, dest_dir: str) -> None:
    ensure_dir(dest_dir)
    cmd = ["kaggle", "datasets", "download", "-d", slug, "-p", dest_dir, "--unzip"]
    try:
        print(f"Downloading Kaggle dataset {slug} to {dest_dir}")
        subprocess.run(cmd, check=True)
    except Exception as exc:  # noqa: BLE001
        print(f"Kaggle download failed for {slug}: {exc}\nEnsure kaggle CLI is installed and API token is configured.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download datasets (prefers Kaggle slugs).")
    parser.add_argument("--dest", type=str, default="data/raw", help="Destination root")
    parser.add_argument("--config", type=str, default="configs/data_debug.yaml", help="Config file with Kaggle slugs")
    args = parser.parse_args()

    ensure_dir(args.dest)
    cfg = load_yaml(args.config)
    ds = cfg.get("dataset", {})

    kaggle_slugs = {
        "gtsrb": ds.get("gtsrb_kaggle"),
        "gtsdb": ds.get("gtsdb_kaggle"),
        "pothole": ds.get("pothole_kaggle"),
    }
    for name, slug in kaggle_slugs.items():
        if slug:
            download_kaggle(slug, os.path.join(args.dest, name))

    # Optional tiny sample fallback
    sample_zips = {
        "gtsrb_sample.zip": "https://github.com/uoftds/kits19/blob/master/data/samples/gtsrb_sample.zip?raw=1",
    }
    for name, url in sample_zips.items():
        zip_path = os.path.join(args.dest, name)
        try:
            print(f"Downloading sample {url} -> {zip_path}")
            download(url, zip_path)
            unzip(zip_path, args.dest)
        except Exception as exc:  # noqa: BLE001
            print(f"Failed to download sample {url}: {exc}")
            if os.path.exists(zip_path):
                os.remove(zip_path)
    print("Done.")


if __name__ == "__main__":
    main()
