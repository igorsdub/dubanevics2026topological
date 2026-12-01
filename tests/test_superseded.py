"""Products of older code are moved aside on publish and by ``prune``; others coexist."""

import json
import os
from pathlib import Path

import pytest

from dubanevics2026topological.landscape.products import _publish
from dubanevics2026topological.results import AmbiguousParentError, RunContext, load
from dubanevics2026topological.results.processed import collect
from dubanevics2026topological.results.superseded import (
    SUPERSEDED_DIRNAME,
    main,
    prune,
)

PARAMS = {"graph": "full", "tree": "nominal"}


def _context(tmp_path: Path) -> RunContext:
    return RunContext(root=tmp_path, env={})


def _write(directory: Path) -> None:
    (directory / "table.txt").write_text("x", encoding="utf-8")


def _publish_one(context, kind="tree_layout", identity=None, params=PARAMS, **extra):
    return _publish(
        kind,
        params,
        {**params, **(identity or {})},
        context=context,
        input_data_sha256s={},
        parents=(),
        code_paths=(),
        write_artifacts=_write,
        **extra,
    )[0]


def _kinds(context, kind="tree_layout"):
    return sorted(
        p.name
        for p in (context.output_root / kind).iterdir()
        if not p.name.startswith(".") and p.is_dir()
    )


def test_new_code_digest_moves_the_old_sibling_aside(tmp_path):
    context = _context(tmp_path)
    old = _publish_one(context, identity={"layout_code_digest": {"0": "a"}})
    new = _publish_one(context, identity={"layout_code_digest": {"0": "b"}})
    assert old != new
    assert _kinds(context) == [new.name]
    assert (
        context.output_root
        / SUPERSEDED_DIRNAME
        / "tree_layout"
        / old.name
        / "manifest.json"
    ).is_file()
    assert load("tree_layout", context=context).path == new


def test_republish_of_an_unchanged_product_also_supersedes(tmp_path):
    context = _context(tmp_path)
    old = _publish_one(context, identity={"layout_code_digest": {"0": "a"}})
    new = _publish_one(context, identity={"layout_code_digest": {"0": "b"}})
    # An earlier run left the old folder back beside the new one (no supersede then).
    os.replace(
        context.output_root / SUPERSEDED_DIRNAME / "tree_layout" / old.name,
        old,
    )
    assert _kinds(context) == sorted([old.name, new.name])
    again = _publish_one(context, identity={"layout_code_digest": {"0": "b"}})
    assert again == new
    assert _kinds(context) == [new.name]


def test_products_differing_in_a_declared_identity_field_coexist(tmp_path):
    context = _context(tmp_path)
    first = _publish_one(
        context, kind="bootstrap_codon_entropy", identity={"functional_selection": "x"}
    )
    second = _publish_one(
        context, kind="bootstrap_codon_entropy", identity={"functional_selection": "y"}
    )
    assert _kinds(context, "bootstrap_codon_entropy") == sorted(
        [first.name, second.name]
    )
    assert not (context.output_root / SUPERSEDED_DIRNAME).exists()
    assert prune(context.output_root) == []


def test_checkpoints_and_uncovered_kinds_are_untouched(tmp_path):
    context = _context(tmp_path)
    checkpoint = (
        context.output_root / "analysis" / "bootstrap_smoothed_tree" / "a_hash=11111111"
    )
    sibling = (
        context.output_root / "analysis" / "bootstrap_smoothed_tree" / "a_hash=22222222"
    )
    for path in (checkpoint, sibling):
        path.mkdir(parents=True)
        (path / "manifest.json").write_text("{}", encoding="utf-8")
    boot = {"graph": "full", "draws": 5, "seed": 1}
    a = _publish_one(
        context, kind="bootstrap", params=boot, identity={"code_digest": "a"}
    )
    b = _publish_one(
        context, kind="bootstrap", params=boot, identity={"code_digest": "b"}
    )
    assert a.exists() and b.exists()
    assert prune(context.output_root) == []
    assert checkpoint.exists() and sibling.exists()


def test_prune_keeps_the_newest_and_is_idempotent(tmp_path, capsys):
    context = _context(tmp_path)
    old = _publish_one(context, kind="ridges", identity={"code_digest": {"0": "a"}})
    new = _publish_one(context, kind="ridges", identity={"code_digest": {"0": "b"}})
    # Restore the old folder to simulate a tree filled by earlier code, and date it earlier.
    os.replace(context.output_root / SUPERSEDED_DIRNAME / "ridges" / old.name, old)
    manifest = json.loads((old / "manifest.json").read_text())
    manifest["created_at"] = "2000-01-01T00:00:00Z"
    (old / "manifest.json").write_text(json.dumps(manifest))
    moved = prune(context.output_root)
    assert [pair[0] for pair in moved] == [old]
    assert _kinds(context, "ridges") == [new.name]
    assert prune(context.output_root) == []
    assert main(["--output-root", str(context.output_root)]) == 0
    assert "Nothing to move" in capsys.readouterr().out


def test_superseded_products_are_invisible_to_lookup_and_collect(tmp_path):
    context = _context(tmp_path)
    _publish_one(context, identity={"layout_code_digest": {"0": "a"}})
    new = _publish_one(context, identity={"layout_code_digest": {"0": "b"}})
    assert load("tree_layout", context=context).path == new
    collect(context)
    processed = list((context.processed_root).rglob("manifest.json"))
    assert all(SUPERSEDED_DIRNAME not in p.parts for p in processed)
    assert (
        load("tree_layout", context=context).manifest.scientific_id_sha256
        == json.loads((new / "manifest.json").read_text())["scientific_id_sha256"]
    )


def test_ambiguity_message_names_the_recovery(tmp_path):
    context = _context(tmp_path)
    a = _publish_one(
        context, kind="bootstrap_codon_entropy", identity={"functional_selection": "x"}
    )
    _publish_one(
        context, kind="bootstrap_codon_entropy", identity={"functional_selection": "y"}
    )
    with pytest.raises(
        AmbiguousParentError, match=r"created_at .*prune-superseded"
    ) as error:
        load("bootstrap_codon_entropy", context=context)
    assert str(a) in str(error.value)
