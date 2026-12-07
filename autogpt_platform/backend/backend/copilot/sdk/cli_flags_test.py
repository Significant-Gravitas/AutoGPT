"""Every tenant CLI the platform starts gets the same hardened settings."""

import pytest

from .cli_flags import hardened_cli_flags

_ALWAYS = {
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
}


@pytest.mark.parametrize(
    "experimental_betas, expected",
    [
        (False, {**_ALWAYS, "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1"}),
        (True, _ALWAYS),
    ],
    ids=["betas-off", "betas-on"],
)
def test_the_hardened_settings(experimental_betas, expected):
    assert hardened_cli_flags(experimental_betas=experimental_betas) == expected


def test_experimental_betas_are_off_unless_asked_for():
    assert hardened_cli_flags() == hardened_cli_flags(experimental_betas=False)
