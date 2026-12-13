"""pyproject.toml: what the Comfy Registry checks when publish.yml releases a version."""
import os
import re

from conftest import ROOT

# The Registry rejects a description that is too long ("description is too long"). It
# accepted 976 characters (1.20.x) and rejected 1030 (1.21.0); the exact limit is not
# documented, so stay at or below the longest length known to work.
MAX_DESCRIPTION = 976


def _field(name):
    text = open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8").read()
    match = re.search(rf'^{name}\s*=\s*"([^"]*)"\s*$', text, re.M)
    assert match, f"{name} not found in pyproject.toml"
    return match.group(1)


def test_description_fits_the_registry():
    description = _field("description")
    assert description.strip()
    assert len(description) <= MAX_DESCRIPTION, (
        f"description is {len(description)} characters; the Comfy Registry rejects long ones "
        f"(keep it at most {MAX_DESCRIPTION}). Describe the pack, not every node."
    )


def test_version_is_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+", _field("version"))
