"""The live-object step of .github/workflows/staleness-check.yml, run as written.

The step's shell is extracted from the workflow file and run with `curl` and
`date` replaced by stubs on PATH: `curl` answers from per-object fixture files
(or fails), and `date +%s` returns a fixed clock. Covers the writer-aware
thresholds (a healthy off-mode trains.json at 240 s must pass) and that both
objects are checked when one fetch fails.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

WORKFLOW = (
    Path(__file__).resolve().parents[1]
    / ".github"
    / "workflows"
    / "staleness-check.yml"
)
STEP = "- name: Check live object freshness (v1/arrivals.json, v1/trains.json)"
NOW = 1_800_000_000

pytestmark = pytest.mark.skipif(shutil.which("jq") is None, reason="the step needs jq")


def step_script() -> str:
    lines = WORKFLOW.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == STEP)
    run = start + 1
    assert lines[run].strip() == "run: |"
    indent = len(lines[run + 1]) - len(lines[run + 1].lstrip())
    body: list[str] = []
    for line in lines[run + 1 :]:
        if line.strip() and len(line) - len(line.lstrip()) < indent:
            break
        body.append(line[indent:])
    return "\n".join(body) + "\n"


def run_step(
    tmp_path: Path, objects: dict[str, dict[str, object] | None]
) -> subprocess.CompletedProcess[str]:
    """Run the step with `objects` served by name (None: the fetch fails)."""
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    for name, doc in objects.items():
        if doc is None:
            (fixtures / f"{name}.fail").touch()
        else:
            (fixtures / f"{name}.json").write_text(json.dumps(doc))
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (stubs / "curl").write_text(
        "#!/bin/bash\n"
        'out=""; url=""\n'
        'while [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift;; --max-time) shift;; -*) ;; *) url="$1";; esac; shift; done\n'
        'name=$(basename "${url%%\\?*}" .json)\n'
        'if [ -e "$FIXTURES/$name.fail" ]; then echo "curl: (22) 404" >&2; exit 22; fi\n'
        'cp "$FIXTURES/$name.json" "$out"\n'
    )
    (stubs / "date").write_text(f"#!/bin/bash\necho {NOW}\n")
    for stub in ("curl", "date"):
        (stubs / stub).chmod(0o755)
    out = tmp_path / "out"
    out.mkdir()
    env = {
        "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}",
        "FIXTURES": str(fixtures),
        "RUNNER_TEMP": str(out),
    }
    return subprocess.run(
        ["bash", "-c", step_script()],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def obj(age: int, writer: str | None) -> dict[str, object]:
    doc: dict[str, object] = {"observed_at": NOW - age}
    if writer is not None:
        doc["writer"] = writer
    return doc


def test_live_publisher_objects_within_180s_pass(tmp_path: Path) -> None:
    result = run_step(
        tmp_path, {"arrivals": obj(20, "live_clock"), "trains": obj(170, "live_clock")}
    )
    assert result.returncode == 0, result.stdout


def test_healthy_off_mode_trains_at_240s_passes(tmp_path: Path) -> None:
    result = run_step(
        tmp_path, {"arrivals": obj(40, "minute_run"), "trains": obj(240, "minute_run")}
    )
    assert result.returncode == 0, result.stdout
    assert "threshold=420s" in result.stdout


@pytest.mark.parametrize(
    ("arrivals", "trains"),
    [
        (obj(20, "live_clock"), obj(240, "live_clock")),
        (obj(20, None), obj(240, None)),
        (obj(40, "minute_run"), obj(421, "minute_run")),
        (obj(181, "minute_run"), obj(40, "minute_run")),
    ],
    ids=[
        "live-trains-240s",
        "unstamped-trains-240s",
        "off-trains-421s",
        "off-arrivals-181s",
    ],
)
def test_stale_object_fails(
    tmp_path: Path, arrivals: dict[str, object], trains: dict[str, object]
) -> None:
    result = run_step(tmp_path, {"arrivals": arrivals, "trains": trains})
    assert result.returncode == 1
    assert "::error::" in result.stdout


def test_a_failed_fetch_still_checks_the_other_object(tmp_path: Path) -> None:
    result = run_step(tmp_path, {"arrivals": None, "trains": obj(500, "live_clock")})
    assert result.returncode == 1
    assert "::error::arrivals: could not fetch" in result.stdout
    assert "::error::trains:" in result.stdout


def test_a_failed_fetch_fails_the_step_even_when_the_other_is_fresh(
    tmp_path: Path,
) -> None:
    result = run_step(tmp_path, {"arrivals": obj(20, "live_clock"), "trains": None})
    assert result.returncode == 1
    assert "arrivals observed_at=" in result.stdout
    assert "::error::trains: could not fetch" in result.stdout
