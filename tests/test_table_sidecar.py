"""Tracked table JSON carries values only: no byte hash, commit hash or absolute path."""

from __future__ import annotations

import json
import re
from pathlib import Path

from dubanevics2026topological.tables.candidate_band_comparison import (
    comparison_rows,
    write_table,
)
from dubanevics2026topological.tables.sidecar import (
    PROVENANCE_DIR,
    public_view,
    write_sidecar,
)
from test_candidate_band_comparison import _nominal

HEX = re.compile(r"[0-9a-f]{40,64}")

FINGERPRINT = {
    "candidate_functional_threshold": {
        "cutoff": "median_reflected",
        "input_dir": "data/reference/inputs_gen3c790c3e_3c16ddf2",
        "q": 0.05,
        "table_sha256": "a" * 64,
    },
    "candidate_selection": {
        "fdr_table_sha256": "b" * 64,
        "functional_set_sha256": "c" * 64,
        "functional_vertex_count": 12960,
    },
    "files": {"topographer:/flash/venv/topographer/__init__.py": "d" * 64},
    "growth_rates_checkpoint": {
        "artifacts": {"growth_rates.parquet": "e" * 64},
        "execution_context": {
            "resolved_context": {"root": "/flash/run/repo"},
            "sha256": "f" * 64,
        },
        "fingerprint": {"config": {"time_unit": "generations"}, "files": {"uv.lock": "1" * 64}},
    },
}


def test_public_view_drops_hashes_and_machine_paths_and_keeps_values() -> None:
    view = public_view(FINGERPRINT)
    text = json.dumps(view)
    assert not HEX.search(text)
    assert "/flash" not in text
    assert view["candidate_selection"] == {"functional_vertex_count": 12960}
    assert view["candidate_functional_threshold"] == {"cutoff": "median_reflected", "q": 0.05}
    assert view["growth_rates_checkpoint"]["fingerprint"] == {
        "config": {"time_unit": "generations"}
    }


def test_write_sidecar_keeps_the_full_record_out_of_the_table_json(tmp_path: Path) -> None:
    path = tmp_path / "table.json"
    write_sidecar(path, {"schema": 1, "table_identity_sha256": "a" * 64, "rows": 3})
    assert json.loads(path.read_text()) == {"schema": 1, "rows": 3}
    full = json.loads((tmp_path / PROVENANCE_DIR / "table.json").read_text())
    assert full["table_identity_sha256"] == "a" * 64


def test_candidate_band_json_has_no_fingerprint_digest_or_path(tmp_path: Path) -> None:
    directory = tmp_path / "canonical" / "candidate_band_comparison"
    sidecar = tmp_path / ".candidate-band-comparison-provenance.json"
    write_table(
        directory,
        comparison_rows(_nominal(), _nominal()),
        n_replicates=10000,
        seed=20261019,
        band_quantile=0.95,
        provenance={"schema": 1, "seed": 20261019, "bootstrap_fingerprint": FINGERPRINT},
        sidecar=sidecar,
    )
    tracked = (directory / "candidate_band_comparison.json").read_text()
    assert not HEX.search(tracked) and "/flash" not in tracked
    assert json.loads(tracked)["seed"] == 20261019
    assert "/flash" in sidecar.read_text()
