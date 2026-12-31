import pytest

from backend.blocks.serpapi._config import serpapi
from backend.blocks.serpapi.conftest import FakeSerpApi
from backend.blocks.serpapi.engine_search import SerpApiEngineSearchBlock
from backend.util.exceptions import BlockInputError

CREDENTIALS = serpapi.get_test_credentials()


async def run_block(**inputs) -> dict[str, list]:
    block = SerpApiEngineSearchBlock()
    data = block.Input(credentials=CREDENTIALS.model_dump(), **inputs)
    outputs: dict[str, list] = {}
    async for name, value in block.run(data, credentials=CREDENTIALS):
        outputs.setdefault(name, []).append(value)
    return outputs


async def test_sends_engine_query_and_parameters(serpapi_server: FakeSerpApi):
    await run_block(engine="google_jobs", query="nurse", parameters={"hl": "de"})

    sent = serpapi_server.received[0]
    assert {k: sent[k] for k in ("engine", "q", "hl")} == {
        "engine": "google_jobs",
        "q": "nurse",
        "hl": "de",
    }


async def test_parameters_cannot_override_what_the_block_sets(
    serpapi_server: FakeSerpApi,
):
    await run_block(
        engine="google_news",
        query="ai",
        parameters={
            "api_key": "someone-elses",
            "output": "html",
            "engine": "bing",
            "async": "true",
            "json_restrictor": "organic_results",
            "q": "overridden",
        },
    )

    sent = serpapi_server.received[0]
    assert sent["api_key"] == CREDENTIALS.api_key.get_secret_value()
    assert (sent["output"], sent["engine"], sent["q"]) == ("json", "google_news", "ai")
    assert "async" not in sent
    assert "json_restrictor" not in sent


async def test_empty_query_leaves_q_to_the_parameters(serpapi_server: FakeSerpApi):
    await run_block(engine="youtube", parameters={"search_query": "lofi"})

    sent = serpapi_server.received[0]
    assert sent["search_query"] == "lofi"
    assert "q" not in sent


async def test_outputs_the_json_and_search_id(serpapi_server: FakeSerpApi):
    serpapi_server.reply(
        200, {"search_metadata": {"id": "abc", "status": "Success"}, "jobs": []}
    )

    outputs = await run_block(engine="google_jobs", query="nurse")

    assert outputs["response"][0]["jobs"] == []
    assert outputs["search_id"] == ["abc"]


@pytest.mark.parametrize("engine", ["../account", "Google", "google news", ""])
async def test_bad_engine_names_are_input_errors(
    serpapi_server: FakeSerpApi, engine: str
):
    with pytest.raises(BlockInputError):
        await run_block(engine=engine, query="x")

    assert serpapi_server.received == []


def test_engine_and_query_show_without_opening_advanced():
    properties = SerpApiEngineSearchBlock.Input.jsonschema()["properties"]

    assert properties["engine"]["advanced"] is False
    assert properties["query"]["advanced"] is False
