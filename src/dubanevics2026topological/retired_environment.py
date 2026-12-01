"""Fail fast when an environment variable under a retired name is set.

Variables take the package name (``DUBANEVICS2026TOPOLOGICAL_``); the BarSeq export
folder takes the barseqfit name (``BARSEQFIT_EXPORT``). An old name is never read, so
setting one would silently do nothing; every entry point calls
``check_retired_environment`` instead, which names each old variable found and its
replacement. Standard library only, so any module may import it.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

OLD_PREFIX = "FITNESSTREE_"
NEW_PREFIX = "DUBANEVICS2026TOPOLOGICAL_"

# Old names that are not covered by the FITNESSTREE_ -> DUBANEVICS2026TOPOLOGICAL_ prefix rule.
RETIRED_NAMES: dict[str, str] = {
    "PAPKOU2023_BARSEQ_EXPORT": "BARSEQFIT_EXPORT",
    "FITNESSTREE_RUN": NEW_PREFIX + "RUN_ID",
}


# The config key ``barseq_export_env`` is part of the growth-rate and contrast
# fingerprints, so its value stays the old name; this is the variable it stands for.
CONFIG_BARSEQ_EXPORT_NAME = "PAPKOU2023_BARSEQ_EXPORT"
BARSEQ_EXPORT_ENV = "BARSEQFIT_EXPORT"


class RetiredEnvironmentError(ValueError):
    """An environment variable under a retired name is set."""


def retired_names_in(env: Mapping[str, str]) -> dict[str, str]:
    """Each retired name set to a non-empty value in ``env`` with its replacement.

    An empty value (the old ``.env.example`` shipped ``PAPKOU2023_BARSEQ_EXPORT=``) cannot
    change behaviour, so it is not reported; the justfile guard does the same.
    """
    found: dict[str, str] = {}
    for name in sorted(env):
        if not env[name]:
            continue
        if name in RETIRED_NAMES:
            found[name] = RETIRED_NAMES[name]
        elif name.startswith(OLD_PREFIX):
            found[name] = NEW_PREFIX + name[len(OLD_PREFIX) :]
    return found


def check_retired_environment(env: Mapping[str, str] | None = None) -> None:
    """Raise one ``RetiredEnvironmentError`` listing every retired name set in ``env``.

    ``env`` defaults to ``os.environ``.
    """
    found = retired_names_in(os.environ if env is None else env)
    if not found:
        return
    lines = [f"  {old} -> {new}" for old, new in found.items()]
    raise RetiredEnvironmentError(
        "Retired environment variable names are set and would be ignored. "
        "Rename or unset them:\n" + "\n".join(lines)
    )
