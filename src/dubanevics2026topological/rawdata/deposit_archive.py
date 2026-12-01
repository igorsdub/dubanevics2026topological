"""``just deposit-archive``: pack ``data/processed/`` into the zip that ``just fetch-data`` unpacks.

The zip is ``dubanevics2026topological-results-<version>.zip`` (version from
pyproject.toml), written to ``data/interim/deposit/``. Members are the files of
``data/processed/`` under their relative paths, ``MANIFEST.tsv`` at the root, sorted, with
a fixed timestamp and permissions, so the same input in the same environment gives the same
bytes (the compressed stream depends on the zlib build, so other machines may differ). The
archive is refused unless the folder passes its manifest check and every member's sha256,
computed while it is packed, equals its ``MANIFEST.tsv`` entry; the output directory must be
outside the folder. Its name must not start with
``papkou2023`` (``fetch-data`` routes those names to the Papkou store).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tomllib
import zipfile
from pathlib import Path

from dubanevics2026topological.rawdata import files as fs
from dubanevics2026topological.results import RunContext
from dubanevics2026topological.results import processed

ARCHIVE_STEM = "dubanevics2026topological-results"
DEFAULT_OUTPUT_DIRECTORY = fs.REPO_ROOT / "data" / "interim" / "deposit"
FIXED_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
FILE_MODE = 0o644
COMPRESSION_LEVEL = 6


def package_version(repo_root: Path = fs.REPO_ROOT) -> str:
    """The package version, read from ``pyproject.toml``."""
    with open(repo_root / "pyproject.toml", "rb") as handle:
        return tomllib.load(handle)["project"]["version"]


def archive_name(version: str) -> str:
    name = f"{ARCHIVE_STEM}-{version}.zip"
    if name.startswith("papkou2023"):
        raise ValueError(f"{name} would be routed to the Papkou store by fetch-data")
    return name


def member_names(root: Path) -> list[str]:
    """Sorted relative paths of every file under ``root`` (``MANIFEST.tsv`` included)."""
    # The files the manifest check covers, plus the manifest itself.
    names = [path.relative_to(root).as_posix() for path in processed._files(root)]
    names.append(processed.MANIFEST_NAME)
    return sorted(names)


def build_archive(root: Path, target: Path) -> Path:
    """Write the deterministic zip of ``root`` to ``target``; refuse a failing manifest."""
    root = Path(root)
    try:
        problems = processed.check_manifest(root)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Refusing to build the archive: {error}") from error
    if problems:
        shown = "; ".join(problems[:5])
        raise SystemExit(
            f"Refusing to build the archive: {root} fails its manifest check "
            f"({len(problems)} problems, first: {shown})."
        )
    target = Path(target)
    resolved_root = root.resolve()
    if target.parent.resolve().is_relative_to(resolved_root):
        raise SystemExit(
            f"Refusing to build the archive: the output directory {target.parent} is inside {root}."
        )
    expected = processed._read_manifest(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=COMPRESSION_LEVEL) as archive:
            for name in member_names(root):
                source = root / name
                size = source.stat().st_size
                info = zipfile.ZipInfo(name, FIXED_TIMESTAMP)
                info.compress_type = zipfile.ZIP_DEFLATED
                # ZipInfo has __slots__ on 3.12: the private name is the per-member level.
                info._compresslevel = COMPRESSION_LEVEL
                info.create_system = 3
                info.external_attr = FILE_MODE << 16
                info.file_size = size
                sha = hashlib.sha256()
                with source.open("rb") as handle, archive.open(
                    info, "w", force_zip64=size >= zipfile.ZIP64_LIMIT
                ) as out:
                    while block := handle.read(fs.CHUNK):
                        sha.update(block)
                        out.write(block)
                if name != processed.MANIFEST_NAME and (
                    name not in expected or sha.hexdigest() != expected[name][1]
                ):
                    raise SystemExit(
                        f"Refusing to build the archive: {name} is not in MANIFEST.tsv or "
                        "changed after the manifest check (sha256 differs from MANIFEST.tsv)."
                    )
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def digests(path: Path) -> tuple[str, str]:
    """md5 and sha256 of a file."""
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(fs.CHUNK):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    args = parser.parse_args(argv)
    root = args.root if args.root is not None else Path(RunContext().processed_root)
    target = build_archive(
        root, args.out_dir / archive_name(package_version())
    )
    md5, sha = digests(target)
    print(target)
    print(f"size   {target.stat().st_size} bytes")
    print(f"md5    {md5}")
    print(f"sha256 {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
