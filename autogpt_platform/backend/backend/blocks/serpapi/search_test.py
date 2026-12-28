import pytest

from backend.blocks.serpapi._config import serpapi
from backend.blocks.serpapi.conftest import FakeSerpApi
from backend.blocks.serpapi.search import SerpApiGoogleSearchBlock

CREDENTIALS = serpapi.get_test_credentials()


async def run_block(**inputs) -> dict[str, list]:
    block = SerpApiGoogleSearchBlock()
    data = block.Input(credentials=CREDENTIALS.model_dump(), **inputs)
    outputs: dict[str, list] = {}
    async for name, value in block.run(data, credentials=CREDENTIALS):
        outputs.setdefault(name, []).append(value)
    return outputs


async def test_sends_query_location_country_and_language(
    serpapi_server: FakeSerpApi,
):
    await run_block(
        query="pizza", location="Austin, Texas", country="us", language="en"
    )

    sent = serpapi_server.received[0]
    assert {k: sent[k] for k in ("engine", "q", "location", "gl", "hl")} == {
        "engine": "google",
        "q": "pizza",
        "location": "Austin, Texas",
        "gl": "us",
        "hl": "en",
    }


async def test_empty_optional_inputs_are_not_sent(serpapi_server: FakeSerpApi):
    await run_block(query="pizza")

    assert set(serpapi_server.received[0]) == {"engine", "q", "api_key", "output"}


async def test_outputs_results_in_rank_order_with_the_answer(
    serpapi_server: FakeSerpApi,
):
    outputs = await run_block(query="100 usd to eur", max_results=2)

    assert [r.position for r in outputs["results"][0]] == [1, 2]
    assert [r.position for r in outputs["result"]] == [1, 2]
    assert outputs["answer"] == ["93.37 Euro"]
    assert outputs["context"][0].count("](https://") == 2


async def test_no_results_outputs_an_empty_list_and_no_answer(
    serpapi_server: FakeSerpApi,
):
    serpapi_server.reply(200, {"search_metadata": {"status": "Success"}})

    outputs = await run_block(query="zqxj")

    assert outputs == {"results": [[]], "context": [""]}


@pytest.mark.parametrize("max_results", [0, 11])
def test_max_results_is_one_results_page(max_results: int):
    with pytest.raises(ValueError):
        SerpApiGoogleSearchBlock.Input(
            credentials=CREDENTIALS.model_dump(), query="x", max_results=max_results
        )
