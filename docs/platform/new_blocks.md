---
description: Build an AutoGPT Platform block. Copy the closest tested example, follow the rules every block must pass, then test it and regenerate the block docs.
layout:
  description:
    visible: false
---

# Build your own Blocks

A block is one step in a workflow: a Python class with an `Input` schema, an `Output` schema and an async `run` method that yields outputs. The platform finds new blocks on its own, so there's nothing to register: add the file, and the loader picks your block up.

This page tells you which existing block to copy, the rules every block has to follow, and how to test and document yours. For the code itself, read the blocks in the repository. Each one runs its own test in CI, so a block you copy is known to work. To run the platform locally, see [Setting Up AutoGPT](getting-started.md).

## Copy the closest example

Blocks live in [`autogpt_platform/backend/backend/blocks/`](https://github.com/Significant-Gravitas/AutoGPT/tree/master/autogpt_platform/backend/backend/blocks). Start from the one that does what yours will do:

| Your block… | Start from | Look at |
| --- | --- | --- |
| only works on its inputs: no network, no credentials | [`code_extraction_block.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/blocks/code_extraction_block.py), or the [minimal block](#a-minimal-block) below | `effect=BlockEffect.NONE`, `test_input` and `test_output` |
| calls a public API that needs no key | `GetWikipediaSummaryBlock` in [`search.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/blocks/search.py) | the `GetRequest` helper, and `test_mock` standing in for the network call |
| calls an API with an API key | [`tavily/`](https://github.com/Significant-Gravitas/AutoGPT/tree/master/autogpt_platform/backend/backend/blocks/tavily) | `_config.py` (`ProviderBuilder` with `.with_api_key`), `tavily.credentials_field()` and `tavily.get_test_credentials()` |
| signs in with OAuth | [`linear/`](https://github.com/Significant-Gravitas/AutoGPT/tree/master/autogpt_platform/backend/backend/blocks/linear) | `_config.py` (`.with_oauth`) and `_oauth.py`, a `BaseOAuthHandler` |
| starts from a webhook the user adds at the service | [`generic_webhook/`](https://github.com/Significant-Gravitas/AutoGPT/tree/master/autogpt_platform/backend/backend/blocks/generic_webhook) | `triggers.py` (`BlockManualWebhookConfig`) and `_webhook.py` |
| registers its own webhook with the service | [`airtable/`](https://github.com/Significant-Gravitas/AutoGPT/tree/master/autogpt_platform/backend/backend/blocks/airtable) | `_webhook.py`, a `BaseWebhooksManager`, and `triggers.py` (`BlockWebhookConfig`) |
| reads or writes files | [`screenshotone.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/blocks/screenshotone.py) | `store_media_file` and `effect=BlockEffect.WORKSPACE` |

Newer providers declare themselves with `ProviderBuilder` in a `_config.py`, as these examples do. Older ones, such as [`github/`](https://github.com/Significant-Gravitas/AutoGPT/tree/master/autogpt_platform/backend/backend/blocks/github) and [`google/`](https://github.com/Significant-Gravitas/AutoGPT/tree/master/autogpt_platform/backend/backend/blocks/google), list their provider in the `ProviderName` enum and register their OAuth handler and webhook manager in central lists, in `backend/integrations/oauth/__init__.py` and `backend/integrations/webhooks/__init__.py`.

## Steps

1. **Create the module.** A provider's blocks go in a package, `blocks/<provider>/`. A block without a provider can be a single module in `blocks/`. Use only lowercase letters, digits and underscores in the names; the loader refuses anything else.
2. **Declare the provider** in `<provider>/_config.py` with `ProviderBuilder`, as the example for your kind of credentials does. Skip this for a block without a provider. A provider that signs in only with OAuth also needs its client ID and secret set, in the environment variables you name in `.with_oauth`. Without them it offers no way to connect, and the loader hides its blocks from the builder and from `test_block.py`.
3. **Write the block class.** Its name ends in `Block`; a shared base class ends in `Base` instead. Give every `Input` and `Output` field a type and a `SchemaField`. A `bool` input needs a default, and an `error` output, if you declare one, is a `str`. The loader refuses a block that breaks any of these.
4. **Give it a fixed ID.** See [Block ID](#block-id).
5. **Declare its effect.** See [Effect](#effect).
6. **Declare what it does with the person** it runs for, with `person_use`. Until then, an expert that a team owns can't use the block. See [What belongs to the person](#what-belongs-to-the-person).
7. **Add its test** in `__init__`: `test_input`, `test_output`, `test_mock` for each method that reaches the network, and `test_credentials` if it takes credentials. See [Test your block](#test-your-block).
8. **Add the provider's icon** as `autogpt_platform/frontend/public/integrations/<provider>.png`. Without it, the builder's block menu shows a broken image.
9. **Regenerate the block docs.** See [Block docs](#block-docs).

## A minimal block

This is a whole block that needs no provider. For anything more, copy an example from the table above.

```python
from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks._person import PersonUse
from backend.data.model import SchemaField


class ReverseTextBlock(Block):
    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        text: str = SchemaField(description="The text to reverse")

    class Output(BlockSchemaOutput):
        reversed_text: str = SchemaField(description="The text, back to front")

    def __init__(self):
        super().__init__(
            id="paste-a-uuid-you-generated-once",  # replace: python -c "import uuid; print(uuid.uuid4())"
            description="Reverses the characters of a piece of text.",
            categories={BlockCategory.TEXT},
            input_schema=ReverseTextBlock.Input,
            output_schema=ReverseTextBlock.Output,
            effect=BlockEffect.NONE,
            test_input={"text": "abc"},
            test_output=[("reversed_text", "cba")],
        )

    async def run(self, input_data: Input, **kwargs) -> BlockOutput:
        yield "reversed_text", input_data.text[::-1]
```

`run` yields each output as a name and a value, and can yield the same output more than once, for example one item at a time. Besides `input_data`, it can take keyword arguments such as `credentials`, one for each credentials input and named the same, and `execution_context`, which file handling needs.

## Rules the examples don't spell out

### Block ID

Saved workflows and the marketplace refer to a block by its ID, so the ID must never change. Generate a version 4 UUID once, for example with `python -c "import uuid; print(uuid.uuid4())"`, and paste it in as a string; `test_block.py` fails any other version. Never compute it: `id=str(uuid.uuid4())` in `__init__` gives the block a new ID every time the server starts, and every workflow that uses it breaks. The loader only checks that the ID is 36 characters long and that no other block has it, so it can't catch that. Don't reuse another block's ID either.

### Effect

`effect` says what running the block does. Otto reads it to decide whether it may run the block without asking first, and `test_block.py` fails any block that doesn't declare one. Choose the lowest value that is true:

- `NONE`: pure computation, with no network, disk or database.
- `READ`: fetches or computes, and changes nothing.
- `WORKSPACE`: writes only to the user's workspace or key-value store.
- `PLATFORM`: changes only the user's own things on the platform.
- `EXTERNAL_JUDGED`: changes something outside the platform where a mistake is cheap, such as a chat message, a label or a draft.
- `EXTERNAL`: changes something outside the platform that is hard to take back, or that reaches people or money in the user's name, such as an email, a payment or a public post.

A `NONE` block must be a standard block, can't take credentials, use a webhook or cost credits, and can't mock anything in its test.

### Error handling

Raise `BlockInputError` when the user has to change an input, and `BlockExecutionError` for a failure they can do something about, such as a rejected key, a missing resource or a rate limit. Both are in `backend.util.exceptions`, and a plain `ValueError` counts as a `BlockExecutionError`. The platform shows these to the user as theirs to fix. Catch an exception only to raise one of these with a clearer message. Let everything else through, such as running out of credits or a database failure, so it's reported as a platform fault. Many existing blocks don't follow this yet and catch every exception, `GetWikipediaSummaryBlock` among them; leave that catch-all out of the code you copy.

### What belongs to the person

`run` can ask for `user_id` and the `execution_context`, which say whose run it is. Set `person_use` in the class body, also in a block derived from another one, to say what the block does with that (`from backend.blocks._person import PersonUse`):

- `PersonUse.CANT_TELL`: it can't tell whose run it is. It doesn't ask for `user_id` or read it from the `execution_context`, doesn't pass on what else `run` is handed (`**kwargs`), and imports nothing of the platform that keeps people's things. Handing the `execution_context` to `store_media_file` is fine. Most blocks are this kind.
- `PersonUse.NOTHING_OF_THEIRS`: it can tell, and reads or changes nothing of theirs.
- `PersonUse.THEIR_ACCOUNT`: it reads or changes something of theirs that no connection guards, such as their library or what an earlier run saved.

An expert that a team owns can't use a `THEIR_ACCOUNT` block, **nor a block that says nothing**. Everybody else can. No test fails when a block says nothing, unless its source shows that it can tell; the server logs a warning the first time a team's expert is refused it. `architecture_block_person_test.py` reads the source and checks one thing: whether the block can tell whose run it is. It can't see whether a block that can tell uses what is the person's: `NOTHING_OF_THEIRS` on a block that emails its owner would pass. So whoever writes and reviews a block checks that line by hand. Blocks from before this rule are listed in `blocks/_person_unaware.py`, so an example you copy may not show the line.

### HTTP requests

Make HTTP calls through `Requests` from `backend.util.request`, which `backend.sdk` also exports, never through `requests`, `httpx` or `aiohttp` directly. Before it connects, it resolves the host and refuses private and internal addresses (`BLOCKED_IP_NETWORKS` in [`backend/util/request.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/util/request.py)), so a URL a user typed can't reach the platform's own network. The error it raises for a host it can't reach names the host and never the address, which is in the log. It follows redirects and checks every hop the same way; pass `allow_redirects=False` to stop at the first response. On a redirect to another origin it drops `auth=`, cookies and every header whose name looks like a credential's, such as `Authorization` or any name containing `key`, `token` or `secret`. Name any other secret header in `sensitive_headers`. A 307 or 308 redirect, or a 301 or 302 of any method but POST, sends the request body again, so pass `allow_redirects=False` when the body carries a credential. By default it raises on an error status; pass `raise_for_status=False` to get the response instead. Hosts in `trusted_origins` skip the address check, so list only fixed hosts you trust there, never a host taken from user input.

### Files

Handle files with `store_media_file` from `backend.util.file`, passing the `execution_context` that `run` receives. Its `return_format` says what you get back:

| `return_format` | Use it to | You get |
| --- | --- | --- |
| `"for_local_processing"` | work on the file with a local tool such as ffmpeg or PIL | a path inside the run's folder; resolve it with `get_exec_file_path` |
| `"for_external_api"` | send the content to another service | a data URI, such as `data:image/png;base64,...` |
| `"for_block_output"` | output a file from your block | a `workspace://` reference when Otto runs the block, and a data URI in a workflow |

Always use `"for_block_output"` for a file your block outputs.

### Several credentials inputs

A block can take more than one credentials input. Name each one `credentials` or something ending in `_credentials`, and give `run` a parameter with the same name. If more than one is required, `test_credentials` is a dict from each parameter name to its test credentials.

### Inputs with several shapes

For an input that takes one of several shapes, use a union of Pydantic models with `SchemaField(discriminator="<field>")`, where each model has a `Literal` field naming its shape. Like any input, it's required unless it has a default. The `timing` input in [`google/calendar.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/blocks/google/calendar.py) is an example, and its `default_factory` starts it as one of its shapes.

## Test your block

`backend/blocks/test/test_block.py` runs every block. It calls `run` with `test_input` and `test_credentials`, replaces each method named in `test_mock` with the function you gave, and compares what the block yields with `test_output`. If `test_input` or `test_output` is empty, the test passes without running the block, so give a block that takes no input `test_input=[{}]`. In `test_output`, a type in place of a value, as in `("summary", str)`, accepts any value of that type, and a function is called with the value and must return true. The same file checks the effect rules.

```bash
cd autogpt_platform/backend
poetry run pytest backend/blocks/test/test_block.py -k ReverseTextBlock
```

Use your block's class name in place of `ReverseTextBlock`.

For logic the inline test can't reach, add a `<module>_test.py` next to the block. The loader skips `*_test.py` and `test_*.py` files, so the test doesn't run at startup. [`slack/slack_test.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/blocks/slack/slack_test.py) calls blocks directly, and `await execute_block_test(MyBlock())` from `backend.util.test` runs a block's inline test from your own async test. [Running tests](https://agpt.co/docs/contribute/testing) covers the rest of the suite.

## Block docs

Every block has a generated page under `docs/integrations/`. After you add or change a block, regenerate them:

```bash
cd autogpt_platform/backend
poetry run python scripts/generate_block_docs.py
```

CI runs the same script with `--check` on every pull request that touches `backend/blocks/` or `docs/integrations/`, and fails if a page is out of date. Text you write between `<!-- MANUAL: use_case -->` and `<!-- END MANUAL -->` in a generated page survives regeneration. The generator keeps `how_it_works` and `extras` sections the same way, and the page-level `file_description` and `additional_content`.

## Reference

The docstrings in these files are the reference for each part:

- `Block`, `BlockSchemaInput`, `BlockSchemaOutput`, `BlockEffect` and `BlockWebhookConfig`: [`backend/blocks/_base.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/blocks/_base.py)
- `SchemaField`, `CredentialsField` and the credentials models: [`backend/data/model.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/data/model.py)
- `ProviderBuilder`: [`backend/sdk/builder.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/sdk/builder.py), with more in the [Block SDK Guide](block-sdk-guide.md)
- `BaseOAuthHandler`: [`backend/integrations/oauth/base.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/integrations/oauth/base.py). For the whole sign-in flow, see [OAuth integration flow](https://agpt.co/docs/contribute/oauth-integration-flow-documentation).
- `BaseWebhooksManager`: [`backend/integrations/webhooks/_base.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/integrations/webhooks/_base.py)
- `Requests`: [`backend/util/request.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/util/request.py)
- `store_media_file`: [`backend/util/file.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/util/file.py)
- `BlockInputError` and `BlockExecutionError`: [`backend/util/exceptions.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/util/exceptions.py)
