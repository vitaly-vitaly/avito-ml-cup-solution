#!/usr/bin/env python3
"""Download and safely extract the official competition archive; supports resume."""

import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

URL = "https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip"
EXPECTED_BYTES = 19_246_962_474


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    archive = args.output / "downloads/competition.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists() or archive.stat().st_size != EXPECTED_BYTES:
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "5",
                "--continue-at",
                "-",
                "--output",
                str(archive),
                URL,
            ],
            check=True,
        )
    if archive.stat().st_size != EXPECTED_BYTES:
        raise ValueError("Archive size does not match the official snapshot")
    root = args.output.resolve()
    with zipfile.ZipFile(archive) as bundle:
        pending = []
        for info in bundle.infolist():
            path = (root / info.filename).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Unsafe archive path: {info.filename}")
            if path.exists() and path.stat().st_size == info.file_size:
                continue
            pending.append((info, path))
        total = sum(info.file_size for info, _ in pending)
        if shutil.disk_usage(root).free < total:
            raise OSError(f"Need {total / 2**30:.1f} GiB free for extraction")
        for info, path in pending:
            if info.is_dir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".extracting")
            # Reading to EOF verifies CRC; publish the file only after that succeeds.
            with bundle.open(info) as source, temporary.open("wb") as destination:
                shutil.copyfileobj(source, destination, length=1024 * 1024)
            temporary.replace(path)
    print(f"Dataset ready: {root / 'competition'}")


if __name__ == "__main__":
    main()
