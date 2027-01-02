"""Read only the selected code result through the workflow's public block outputs."""

import pytest
from aiohttp import web

from backend.blocks.anysearch.parallel_search import AnySearchParallelSearchBlock
from backend.blocks.anysearch.search import AnySearchBlock
from backend.blocks.anysearch.test_helpers import _collect, _row, _search_response
from backend.blocks.anysearch.test_http_helpers import anysearch_server
from backend.blocks.data_manipulation import (
    CreateDictionaryBlock,
    FindInDictionaryBlock,
    GetListItemBlock,
)
from backend.util.exceptions import BlockExecutionError

_READ_ID = "github.com/fastapi/fastapi#issue:4681"
_FIRST_CONTENT = (
    f"> read_id: {_READ_ID}\n\n> repo=github.com/fastapi/fastapi | stars=104733"
)
_SECOND_CONTENT = (
    "> Repo: github.com/fastapi/fastapi | Kind: issue | Role: root\n\n### First Check"
)


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
async def test_select_code_result_before_getting_its_id(monkeypatch, parallel):
    requests = []

    async def handler(request):
        payload = await request.json()
        requests.append(payload)
        if "read_id" in payload["params"]:
            rows = [{"content": _SECOND_CONTENT}]
        else:
            rows = [_row(), {"content": _FIRST_CONTENT}]
        return web.json_response(_search_response(rows))

    query = "FastAPI dependency injection"
    inputs = {
        "sub_domain": "code.qa",
        "sub_domain_params": {"precision": "true", "library": "fastapi/fastapi"},
    }
    async with anysearch_server(monkeypatch, handler):
        if parallel:
            first = await _collect(
                AnySearchParallelSearchBlock(), {**inputs, "queries": [query]}
            )
            group = await _collect(
                GetListItemBlock(), {"list": first["results"], "index": 0}
            )
            rows = await _collect(
                FindInDictionaryBlock(), {"input": group["item"], "key": "results"}
            )
            results = rows["output"]
        else:
            first = await _collect(AnySearchBlock(), {**inputs, "query": query})
            results = first["results"]

        async def read(index):
            selected = await _collect(
                GetListItemBlock(), {"list": results, "index": index}
            )
            found = await _collect(
                FindInDictionaryBlock(), {"input": selected["item"], "key": "read_id"}
            )
            params = await _collect(
                CreateDictionaryBlock(), {"values": {"read_id": found["output"]}}
            )
            return await _collect(
                AnySearchBlock(),
                {
                    "query": "continue",
                    "sub_domain": "code.qa",
                    "sub_domain_params": params["dictionary"],
                },
            )

        with pytest.raises(BlockExecutionError, match="read_id"):
            await read(0)
        assert len(requests) == 1
        second = await read(1)

    assert len(requests) == 2
    assert requests[1]["tag"] == requests[0]["tag"] == "code.qa"
    assert requests[1]["params"] == {"read_id": _READ_ID}
    assert second["result"].content == _SECOND_CONTENT
