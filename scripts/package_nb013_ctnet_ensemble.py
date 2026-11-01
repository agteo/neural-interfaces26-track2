"""Validate and package the NB-013 CTNet ensemble without uploading it."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGING_DIR = PROJECT_ROOT / "submissions" / "NB-013-ctnet-ensemble"
DEFAULT_PACKAGE_DIR = PROJECT_ROOT / "submissions" / "NB-013-ctnet-ensemble-package"
DEFAULT_ZIP = PROJECT_ROOT / "submissions" / "NB-013-ctnet-ensemble-ready.zip"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def validated_members() -> list[tuple[Path, str]]:
    manifest = json.loads((STAGING_DIR / "weights.manifest.json").read_text("utf-8"))
    members: list[tuple[Path, str]] = []
    for item in manifest["weights"]:
        run_folder = item["source_experiment"].replace("-", "")
        candidates = list((PROJECT_ROOT.parent / "r" / run_folder).rglob("best.ckpt"))
        if len(candidates) != 1:
            raise RuntimeError(
                f"Expected exactly one {item['source_experiment']} best.ckpt; "
                f"found {len(candidates)}"
            )
        actual = sha256(candidates[0])
        if actual != item["sha256"].upper():
            raise RuntimeError(
                f"{item['source_experiment']} digest mismatch: {actual}"
            )
        members.append((candidates[0], item["archive_name"]))
    return members


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build",
        action="store_true",
        help="Create the flat package folder and ZIP after validation.",
    )
    parser.add_argument("--package-dir", type=Path, default=DEFAULT_PACKAGE_DIR)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    args = parser.parse_args()

    members = validated_members()
    report = {
        "status": "preflight-passed",
        "submission_py": str(STAGING_DIR / "submission.py"),
        "members": [
            {"source": str(source), "archive_name": name, "sha256": sha256(source)}
            for source, name in members
        ],
        "zip_layout": ["submission.py", *[name for _, name in members]],
    }
    if not args.build:
        print(json.dumps(report, indent=2), flush=True)
        return

    package_dir = args.package_dir.resolve()
    zip_path = args.zip.resolve()
    if package_dir.exists() or zip_path.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing package. Choose new --package-dir "
            "and --zip paths after reviewing the prior artifact."
        )
    package_dir.mkdir(parents=True)
    shutil.copy2(STAGING_DIR / "submission.py", package_dir / "submission.py")
    for source, archive_name in members:
        shutil.copy2(source, package_dir / archive_name)
    with zipfile.ZipFile(zip_path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename in report["zip_layout"]:
            archive.write(package_dir / filename, arcname=filename)
    report.update(
        {
            "status": "package-built",
            "package_dir": str(package_dir),
            "zip": str(zip_path),
        }
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
