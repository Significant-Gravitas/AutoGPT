"""Tests for the Exa Websets enrichment blocks."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.blocks.exa.websets_enrichment import (
    ExaCancelEnrichmentBlock,
    ExaDeleteEnrichmentBlock,
    ExaGetEnrichmentBlock,
    WebsetEnrichmentModel,
)
from backend.blocks.exa.websets_fixtures import collect_outputs


class _Option:
    def __init__(self, label):
        self._label = label

    def model_dump(self, by_alias=False):
        return {"label": self._label}


def _sdk_enrichment(**overrides):
    # exa_py parses with use_enum_values=True, so status/format are plain
    # strings, not enums.
    fields = {
        "id": "enr_floss_colors",
        "webset_id": "ws_needlepoint_q4",
        "status": "completed",
        "title": "Floss colors",
        "description": "Colors",
        "format": "options",
        "options": [_Option("DMC")],
        "instructions": None,
        "metadata": {},
        "created_at": None,
        "updated_at": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_from_sdk_keeps_plain_string_format():
    model = WebsetEnrichmentModel.from_sdk(_sdk_enrichment())
    assert model.format == "options"
    assert model.options == ["DMC"]


def test_from_sdk_defaults_missing_format_to_text():
    model = WebsetEnrichmentModel.from_sdk(_sdk_enrichment(format=None))
    assert model.format == "text"


def _mock_exa():
    aexa = MagicMock()
    aexa.websets.enrichments.get = AsyncMock(return_value=_sdk_enrichment())
    aexa.websets.enrichments.delete = AsyncMock(return_value=_sdk_enrichment())
    aexa.websets.enrichments.cancel = AsyncMock(
        return_value=_sdk_enrichment(status="canceled")
    )
    aexa.websets.items.list = AsyncMock(return_value=SimpleNamespace(data=[]))
    return aexa


@pytest.mark.asyncio
async def test_get_enrichment_escapes_ids_and_reports_format():
    aexa = _mock_exa()
    with patch("backend.blocks.exa.websets_enrichment.AsyncExa", return_value=aexa):
        outputs = dict(
            await collect_outputs(
                ExaGetEnrichmentBlock(),
                webset_id="ws_needlepoint_q4#readme",
                enrichment_id="enr_floss_colors?tab=readme",
            )
        )

    aexa.websets.enrichments.get.assert_awaited_once_with(
        webset_id="ws_needlepoint_q4%23readme",
        id="enr_floss_colors%3Ftab%3Dreadme",
    )
    assert outputs["format"] == "options"


@pytest.mark.asyncio
async def test_delete_enrichment_escapes_ids():
    aexa = _mock_exa()
    with patch("backend.blocks.exa.websets_enrichment.AsyncExa", return_value=aexa):
        await collect_outputs(
            ExaDeleteEnrichmentBlock(),
            webset_id="ws_needlepoint_q4#readme",
            enrichment_id="enr_floss_colors",
        )

    aexa.websets.enrichments.delete.assert_awaited_once_with(
        webset_id="ws_needlepoint_q4%23readme", id="enr_floss_colors"
    )


@pytest.mark.asyncio
async def test_cancel_enrichment_escapes_ids():
    aexa = _mock_exa()
    with patch("backend.blocks.exa.websets_enrichment.AsyncExa", return_value=aexa):
        outputs = dict(
            await collect_outputs(
                ExaCancelEnrichmentBlock(),
                webset_id="ws_needlepoint_q4?tab=readme",
                enrichment_id="enr_floss_colors",
            )
        )

    aexa.websets.enrichments.cancel.assert_awaited_once_with(
        webset_id="ws_needlepoint_q4%3Ftab%3Dreadme", id="enr_floss_colors"
    )
    aexa.websets.items.list.assert_awaited_once_with(
        webset_id="ws_needlepoint_q4%3Ftab%3Dreadme", limit=100
    )
    assert outputs["status"] == "canceled"


@pytest.mark.asyncio
@pytest.mark.parametrize("dot_id", [".", ".."])
@pytest.mark.parametrize(
    "block,method",
    [
        (ExaGetEnrichmentBlock, "get"),
        (ExaDeleteEnrichmentBlock, "delete"),
        (ExaCancelEnrichmentBlock, "cancel"),
    ],
)
async def test_dot_segment_enrichment_id_is_rejected(block, method, dot_id):
    # quote() leaves "." / ".." unchanged and HTTP clients normalize them
    # away, so an unrejected ".." would retarget e.g. Delete Enrichment at
    # the delete-webset route. The SDK must never be called.
    aexa = _mock_exa()
    with patch("backend.blocks.exa.websets_enrichment.AsyncExa", return_value=aexa):
        with pytest.raises(ValueError, match="not a valid path segment"):
            await collect_outputs(
                block(), webset_id="ws_needlepoint_q4", enrichment_id=dot_id
            )

    getattr(aexa.websets.enrichments, method).assert_not_awaited()


@pytest.mark.asyncio
async def test_dot_segment_webset_id_is_rejected():
    aexa = _mock_exa()
    with patch("backend.blocks.exa.websets_enrichment.AsyncExa", return_value=aexa):
        with pytest.raises(ValueError, match="not a valid path segment"):
            await collect_outputs(
                ExaDeleteEnrichmentBlock(),
                webset_id="..",
                enrichment_id="enr_floss_colors",
            )

    aexa.websets.enrichments.delete.assert_not_awaited()
