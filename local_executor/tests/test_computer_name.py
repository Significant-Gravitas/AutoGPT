"""The computer's name in the approval page's address.

The rule for which names the page shows has two copies: the page's own
(`autogpt_platform/frontend/src/lib/computer-name.ts`), which decides, and
the program's (`autogpt_local_executor/computer_name.py`), by which a name
the page would not show never goes into an address. The sample names here
are the ones the page's test reads
(`autogpt_platform/frontend/src/lib/__tests__/computer-name.test.ts`), from
the one file, so a rule changed on one side alone fails a test.
"""

from __future__ import annotations

import json
import re
import urllib.parse
from pathlib import Path
from typing import Any

import pytest

from autogpt_local_executor.auth import COMPUTER_NAME_PARAMETER, OAuthFlow
from autogpt_local_executor.computer_name import LONGEST_NAME, name_for_the_approval_page
from autogpt_local_executor.config import ShimConfig

REPOSITORY = Path(__file__).resolve().parents[2]
SAMPLES = (
    REPOSITORY
    / "autogpt_platform"
    / "frontend"
    / "src"
    / "lib"
    / "__tests__"
    / "computer-name-samples.json"
)
NAMES: list[dict[str, Any]] = json.loads(SAMPLES.read_text(encoding="utf-8"))["names"]


def _written(part: Any) -> str:
    """Text, a character by its code point, or a count and a part to repeat."""
    if isinstance(part, str):
        return part
    if isinstance(part, int):
        return chr(part)
    times, repeated = part
    return _written(repeated) * times


def _given(sample: dict[str, Any]) -> str:
    return "".join(_written(part) for part in sample["name"])


def _called(sample: dict[str, Any]) -> str:
    return str(sample["why"])


SHOWN = [sample for sample in NAMES if sample["shown"]]
NOT_SHOWN = [sample for sample in NAMES if not sample["shown"]]


def test_the_names_are_the_ones_the_pages_test_reads() -> None:
    assert len(NAMES) > 100
    assert len(SHOWN) > 20
    # The names the product owner listed, which must go on being sent.
    assert {
        "nt-mbp",
        "DESKTOP-4F7K2Q9",
        "Nicks-MacBook-Pro.local",
        "Nicholas\N{RIGHT SINGLE QUOTATION MARK}s MacBook Pro (2)",
        "Nick's PC",
        "R&D-laptop #2",
    } <= {_given(sample) for sample in SHOWN}


@pytest.mark.parametrize("sample", SHOWN, ids=_called)
def test_a_name_the_page_shows_is_sent(sample: dict[str, Any]) -> None:
    assert name_for_the_approval_page(_given(sample)) == sample.get("as", _given(sample))


@pytest.mark.parametrize("sample", NOT_SHOWN, ids=_called)
def test_a_name_the_page_would_not_show_is_not_sent(sample: dict[str, Any]) -> None:
    assert name_for_the_approval_page(_given(sample)) is None


def _asked_of_the_page(tmp_path: Path, display_name: str) -> dict[str, list[str]]:
    config = ShimConfig(
        platform_url="https://platform.example.com",
        allowed_root=tmp_path,
        audit_log_path=tmp_path / "audit.log",
    ).model_copy(update={"display_name": display_name})
    url = OAuthFlow(config, token_store=object())._build_auth_url(
        "challenge", state="expected-state", redirect_port=41903
    )
    return urllib.parse.parse_qs(urllib.parse.urlparse(url).query, keep_blank_values=True)


@pytest.mark.parametrize("sample", NAMES, ids=_called)
def test_only_a_name_the_page_shows_goes_into_its_address(
    tmp_path: Path, sample: dict[str, Any]
) -> None:
    """The rule is applied before the address is built: a name the page
    would refuse is in no address, where a request log could keep it."""
    asked = _asked_of_the_page(tmp_path, _given(sample))

    if sample["shown"]:
        assert asked[COMPUTER_NAME_PARAMETER] == [sample.get("as", _given(sample))]
    else:
        assert COMPUTER_NAME_PARAMETER not in asked
    assert asked["state"] == ["expected-state"]


def test_the_longest_name_is_the_labels_own_bound(tmp_path: Path) -> None:
    """HELLO's bound for a computer's label, which the page has too."""
    assert LONGEST_NAME == 128
    settings = {"allowed_root": tmp_path, "audit_log_path": tmp_path / "audit.log"}
    assert len(ShimConfig(display_name="a" * LONGEST_NAME, **settings).display_name) == 128
    with pytest.raises(ValueError, match="display_name"):
        ShimConfig(display_name="a" * (LONGEST_NAME + 1), **settings)


def test_a_change_to_the_names_alone_runs_these_tests() -> None:
    """The names live beside the page's rule, in the frontend. The workflow
    that runs these tests starts for that file, on a push and on a pull
    request, as it does for the other frontend files the tests read."""
    workflow = (REPOSITORY / ".github" / "workflows" / "local-executor-ci.yml").read_text(
        encoding="utf-8"
    )
    named = SAMPLES.relative_to(REPOSITORY).as_posix()

    assert len(re.findall(rf'^      - "{re.escape(named)}"', workflow, re.MULTILINE)) == 2
