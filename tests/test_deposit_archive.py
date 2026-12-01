"""The deposit archive: layout, determinism, manifest refusal, round trip through fetch-data.

Small temporary trees only; the real data/processed/ is never packed here.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
import zlib
from pathlib import Path

import pytest

from dubanevics2026topological.rawdata import deposit_archive, fetch_data, files
from dubanevics2026topological.results import processed


class Response(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_tree(root: Path) -> Path:
    (root / "raw").mkdir(parents=True)
    (root / "raw" / "README.md").write_text("raw readme\n")
    (root / "b" / "c").mkdir(parents=True)
    (root / "b" / "c" / "table.tsv").write_text("x\ty\n1\t2\n")
    (root / "a.txt").write_bytes(b"A" * 5000)
    (root / "README.md").write_text("deposit readme\n")
    processed.write_manifest(root)
    return root


def tree_files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_archive_layout_is_sorted_and_relative(tmp_path):
    root = make_tree(tmp_path / "processed")
    target = deposit_archive.build_archive(root, tmp_path / "out" / "x.zip")
    with zipfile.ZipFile(target) as archive:
        names = archive.namelist()
        assert names == sorted(names)
        assert set(names) == {
            "MANIFEST.tsv",
            "README.md",
            "a.txt",
            "b/c/table.tsv",
            "raw/README.md",
        }
        for info in archive.infolist():
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert info.external_attr >> 16 == 0o644


def test_archive_is_deterministic(tmp_path):
    root = make_tree(tmp_path / "processed")
    first = deposit_archive.build_archive(root, tmp_path / "one.zip")
    for path in root.rglob("*"):
        if path.is_file():
            os.utime(path, (1_000_000_000, 1_000_000_000))
            path.chmod(0o600)
    second = deposit_archive.build_archive(root, tmp_path / "two.zip")
    assert first.read_bytes() == second.read_bytes()
    assert deposit_archive.digests(first) == deposit_archive.digests(second)


@pytest.mark.parametrize("damage", ["hash", "extra", "missing", "no_manifest"])
def test_archive_refuses_a_failing_manifest(tmp_path, damage):
    root = make_tree(tmp_path / "processed")
    if damage == "hash":
        (root / "a.txt").write_bytes(b"B" * 5000)
    elif damage == "extra":
        (root / "new.txt").write_text("new")
    elif damage == "missing":
        (root / "a.txt").unlink()
    else:
        (root / "MANIFEST.tsv").unlink()
    target = tmp_path / "out.zip"
    with pytest.raises(SystemExit, match="Refusing"):
        deposit_archive.build_archive(root, target)
    assert not target.exists()


def test_archive_name_follows_the_version_and_avoids_the_papkou_route():
    version = deposit_archive.package_version()
    name = deposit_archive.archive_name(version)
    assert name == f"dubanevics2026topological-results-{version}.zip"
    assert not name.startswith("papkou2023")
    destinations = files.load_config()["ours"]["destinations"]
    assert files.route_destination(name, destinations) == "data/processed"


def test_fetch_data_unpacks_the_archive_into_an_identical_tree(tmp_path):
    root = make_tree(tmp_path / "processed")
    target = deposit_archive.build_archive(root, tmp_path / "out" / "results.zip")
    payload = target.read_bytes()
    md5 = deposit_archive.digests(target)[0]
    api = json.dumps(
        {
            "files": [
                {
                    "key": target.name,
                    "size": len(payload),
                    "checksum": f"md5:{md5}",
                    "links": {"self": "http://z/archive"},
                }
            ]
        }
    ).encode()

    def opener(request):
        return Response(api if "api/records" in request.full_url else payload)

    destinations = files.load_config()["ours"]["destinations"]
    config = {"ours": {"zenodo_record": "42", "destinations": destinations}}
    repo = tmp_path / "repo"
    assert (
        fetch_data.fetch_data(
            config, store=None, repo_root=repo, opener=opener, log=lambda _: None
        )
        == 0
    )
    unpacked = repo / "data" / "processed"
    assert processed.check_manifest(unpacked) == []
    assert tree_files(unpacked) == tree_files(root)


def test_archive_refuses_a_file_changed_after_the_manifest_check(tmp_path, monkeypatch):
    root = make_tree(tmp_path / "processed")

    def check_then_change(checked):
        (checked / "a.txt").write_bytes(b"B" * 5000)  # same size, other bytes
        return []

    monkeypatch.setattr(processed, "check_manifest", check_then_change)
    target = tmp_path / "out" / "x.zip"
    with pytest.raises(SystemExit, match="a.txt"):
        deposit_archive.build_archive(root, target)
    assert not target.exists()
    assert not target.with_name(target.name + ".partial").exists()


def test_archive_refuses_an_output_directory_inside_the_root(tmp_path):
    root = make_tree(tmp_path / "processed")
    with pytest.raises(SystemExit, match="inside"):
        deposit_archive.build_archive(root, root / "deposit" / "x.zip")
    assert not (root / "deposit").exists()
    assert processed.check_manifest(root) == []


def test_archive_refuses_a_file_missing_from_the_manifest(tmp_path, monkeypatch):
    root = make_tree(tmp_path / "processed")

    def check_then_add(checked):
        (checked / "late.txt").write_text("appeared after the check\n")
        return []

    monkeypatch.setattr(processed, "check_manifest", check_then_add)
    target = tmp_path / "out" / "x.zip"
    with pytest.raises(SystemExit, match="late.txt"):
        deposit_archive.build_archive(root, target)
    assert not target.exists()


def test_members_are_compressed_at_the_fixed_level(tmp_path):
    import random

    rng = random.Random(0)
    words = [f"w{rng.randrange(400)}" for _ in range(20000)]
    content = " ".join(words).encode()

    def deflate(level: int) -> bytes:
        compressor = zlib.compressobj(level, zlib.DEFLATED, -15)
        return compressor.compress(content) + compressor.flush()

    assert len(deflate(deposit_archive.COMPRESSION_LEVEL)) != len(deflate(1))
    root = make_tree(tmp_path / "processed")
    (root / "big.txt").write_bytes(content)
    processed.write_manifest(root)
    target = deposit_archive.build_archive(root, tmp_path / "x.zip")
    with zipfile.ZipFile(target) as archive:
        assert all(i.compress_type == zipfile.ZIP_DEFLATED for i in archive.infolist())
        assert archive.getinfo("big.txt").compress_size == len(deflate(deposit_archive.COMPRESSION_LEVEL))


def test_default_root_is_the_run_context_processed_root(tmp_path, monkeypatch, capsys):
    root = make_tree(tmp_path / "processed")

    class Context:
        processed_root = root

    monkeypatch.setattr(deposit_archive, "RunContext", Context)
    monkeypatch.setattr(deposit_archive, "package_version", lambda: "9.9.9")
    assert deposit_archive.main(["--out-dir", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "dubanevics2026topological-results-9.9.9.zip").is_file()


def test_a_record_holding_only_the_zip_routes_to_processed(tmp_path):
    """The record has no README.md of its own: that name would route onto data/processed/README.md."""
    destinations = files.load_config()["ours"]["destinations"]
    name = deposit_archive.archive_name(deposit_archive.package_version())
    assert files.route_destination(name, destinations) == "data/processed"
    assert files.route_destination("README.md", destinations) == "data/processed"
