---
description: Write an AutoGPT Platform block with the SDK's ProviderBuilder, Input and Output schemas and an async run method, then add tests, OAuth and webhooks.
layout:
  description:
    visible: false
---

# Block Creation with SDK

This guide explains how to create new blocks for the AutoGPT Platform using the SDK pattern with advanced features.

{% hint style="info" %}
Start with [Build your own Blocks](new_blocks.md). It lists the tested example block to copy for each kind of integration, and the rules every block has to follow. This page covers the SDK's `ProviderBuilder` in more detail.
{% endhint %}

## Overview

Blocks are reusable components that perform specific tasks in AutoGPT workflows. They can integrate with external services, process data, or perform any programmatic operation.

## Basic Structure

### 1. Create Provider Configuration

First, create a `_config.py` file to configure your provider using the `ProviderBuilder`.

A simple API key provider:

```python
from backend.sdk import BlockCostType, ProviderBuilder

my_provider = (
    ProviderBuilder("my_provider")
    .with_api_key("MY_PROVIDER_API_KEY", "My Provider API Key")
    .with_base_cost(1, BlockCostType.RUN)
    .build()
)
```

An OAuth provider:

```python
from backend.sdk import BlockCostType, ProviderBuilder
from ._oauth import MyProviderOAuthHandler

my_provider = (
    ProviderBuilder("my_provider")
    .with_oauth(
        MyProviderOAuthHandler,
        scopes=["read", "write"],
        client_id_env_var="MY_PROVIDER_CLIENT_ID",
        client_secret_env_var="MY_PROVIDER_CLIENT_SECRET",
    )
    .with_base_cost(1, BlockCostType.RUN)
    .build()
)
```

### 2. Create the Block Class

Create your block file (e.g., `my_block.py`):

```python
from backend.sdk import (
    APIKeyCredentials,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsMetaInput,
    SchemaField,
)
from backend.blocks._person import PersonUse
from ._config import my_provider


class MyBlock(Block):
    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = my_provider.credentials_field(
            description="API credentials for My Provider"
        )
        query: str = SchemaField(description="The query to process")
        limit: int = SchemaField(
            description="Number of results",
            default=10,
            ge=1,
            le=100,
        )
        advanced_option: str = SchemaField(
            description="Advanced setting",
            default="",
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        results: list = SchemaField(description="List of results")
        count: int = SchemaField(description="Total count")

    def __init__(self):
        super().__init__(
            id="paste-a-uuid-you-generated-once",  # replace: python -c "import uuid; print(uuid.uuid4())"
            description="Brief description of what this block does",
            categories={BlockCategory.SEARCH},
            input_schema=self.Input,
            output_schema=self.Output,
            effect=BlockEffect.READ,
        )

    async def run(
        self,
        input_data: Input,
        *,
        credentials: APIKeyCredentials,
        **kwargs
    ) -> BlockOutput:
        results = await self.process_data(
            input_data.query,
            input_data.limit,
            credentials
        )

        yield "results", results
        yield "count", len(results)

    async def process_data(self, query, limit, credentials):
        pass
```

**Input schema fields:**

- **`credentials`**: Use `my_provider.credentials_field()` to add provider authentication
- **`query`**: Simple string field with description
- **`limit`**: Integer field with validation constraints (`ge=1`, `le=100`)
- **`advanced_option`**: Marked with `advanced=True` to hide from basic UI

**Output schema fields:**

- **`results`**: List of results from the block
- **`count`**: Total count of results
- The `error` output pin is already defined on `BlockSchemaOutput`

**Block initialization:**

- **`id`**: A version 4 UUID you generate once and paste in as a string. Never compute it in code: a new ID on every start breaks every saved workflow that uses the block. See [Block ID](new_blocks.md#block-id).
- **`description`**: Brief description of what the block does
- **`categories`**: Choose from `BlockCategory` enum (e.g., SEARCH, AI, PRODUCTIVITY)
- **`input_schema` / `output_schema`**: Assign the Input and Output classes
- **`effect`**: What running the block does, from `BlockEffect`. Every block must declare one. See [Effect](new_blocks.md#effect).

**Run method:**

- Implement your block logic in `process_data()` helper method
- Use `credentials.api_key.get_secret_value()` to read an API key, or `credentials.access_token.get_secret_value()` for OAuth credentials. See [Multiple Auth Types](#multiple-auth-types).
- Use `yield` to output results
- **Don't wrap your logic in a catch-all try/except.** Raise `BlockInputError` or `BlockExecutionError` for errors the user can fix, and let unexpected errors propagate so the executor reports them. See [Error handling](new_blocks.md#error-handling).

## Key Components Explained

### Provider Configuration

{% hint style="info" %}
For a complete API-key provider to copy, see `tavily/` in the [example table](new_blocks.md#copy-the-closest-example).
{% endhint %}

The `ProviderBuilder` registers the provider and what it supports. It allows you to:
- **`.with_api_key()`**: Add API key authentication
- **`.with_oauth()`**: Add OAuth authentication
- **`.with_base_cost()`**: Set what a run costs when it uses the platform's own key for this provider (for example the one `.with_api_key()` reads from the environment); runs on a user's own key are free
- **`.with_webhook_manager()`**: Add webhook support
- **`.with_user_password()`**: Add username/password auth

### Block Schema

- **Input/Output classes**: Define the data structure with `BlockSchemaInput` and `BlockSchemaOutput`
- **SchemaField**: Define individual fields with validation
- **CredentialsMetaInput**: Special field for handling credentials

### Block Implementation

1. **Unique ID**: A version 4 UUID generated once and pasted in as a string
2. **Categories**: Choose from `BlockCategory` enum (e.g., SEARCH, AI, PRODUCTIVITY)
3. **Effect**: Declare what running the block does with `effect=BlockEffect.…`
4. **async run()**: Main execution method that yields outputs
5. **Error handling**: Error output pin is already defined on BlockSchemaOutput

## Advanced Features

### Testing

Add test configuration to your block:

```python
def __init__(self):
    super().__init__(
        # ... other config ...
        test_input={
            "query": "test query",
            "limit": 5,
            "credentials": my_provider.get_test_credentials().model_dump(),
        },
        test_credentials=my_provider.get_test_credentials(),
        test_output=[
            ("results", ["result1", "result2"]),
            ("count", 2)
        ],
        test_mock={
            "process_data": lambda *args, **kwargs: ["result1", "result2"]
        }
    )
```

### OAuth Support

Create an OAuth handler in `_oauth.py`: a subclass of `BaseOAuthHandler` (exported by `backend.sdk`) that implements `get_login_url`, `exchange_code_for_tokens`, `_refresh_tokens` and `revoke_tokens`. [`linear/_oauth.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/blocks/linear/_oauth.py) is a complete example, and the docstrings in [`backend/integrations/oauth/base.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/integrations/oauth/base.py) describe each method.

### Webhook Support

Create a webhook manager in `_webhook.py`: a subclass of `BaseWebhooksManager` (exported by `backend.sdk`) that implements `validate_payload`, `_register_webhook` and `_deregister_webhook`. Override `verify_signature` too if the service signs its deliveries, and `event_id` if it sends an event again when it gets no answer in time, so that a workflow runs once per event. [`airtable/_webhook.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/blocks/airtable/_webhook.py) is an example. For a webhook the user sets up by hand at the service, subclass `ManualWebhookManagerBase` instead, as [`generic_webhook/_webhook.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/autogpt_platform/backend/backend/blocks/generic_webhook/_webhook.py) does.

## File Organization

```
backend/blocks/my_provider/
├── __init__.py          # Export your blocks
├── _config.py           # Provider configuration
├── _oauth.py           # OAuth handler (optional)
├── _webhook.py         # Webhook manager (optional)
├── _api.py             # API client wrapper (optional)
├── models.py           # Data models (optional)
└── my_block.py         # Block implementations
```

## Best Practices

1. **Error Handling**: Use `BlockInputError` for validation failures and `BlockExecutionError` for runtime errors (import from `backend.util.exceptions`). These inherit from `ValueError` so the executor treats them as user-fixable. See [Error handling](new_blocks.md#error-handling) for details.
2. **Credentials**: Use the provider's `credentials_field()` method
3. **Validation**: Use SchemaField constraints (ge, le, min_length, etc.)
4. **Categories**: Choose appropriate categories for discoverability
5. **Advanced Fields**: Mark complex options as `advanced=True`
6. **Async Operations**: Use `async`/`await` for I/O operations
7. **API Clients**: Use `Requests()` from SDK or external libraries
8. **Testing**: Include test inputs/outputs for validation

## Common Patterns

### Making API Requests

```python
from backend.sdk import Requests

async def run(self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs):
    headers = {
        "Authorization": f"Bearer {credentials.api_key.get_secret_value()}",
        "Content-Type": "application/json"
    }

    response = await Requests().post(
        "https://api.example.com/endpoint",
        headers=headers,
        json={"query": input_data.query}
    )

    data = response.json()
    yield "results", data.get("results", [])
```

### Multiple Auth Types

```python
async def run(
    self,
    input_data: Input,
    *,
    credentials: OAuth2Credentials | APIKeyCredentials,
    **kwargs
):
    if isinstance(credentials, OAuth2Credentials):
        # Handle OAuth credentials
        token = credentials.access_token.get_secret_value()
    else:
        # Handle API key credentials
        token = credentials.api_key.get_secret_value()
```

**Authentication types:**

- **`OAuth2Credentials`**: Access token via `credentials.access_token.get_secret_value()`
- **`APIKeyCredentials`**: API key via `credentials.api_key.get_secret_value()`

### Handling Files

When your block works with files (images, videos, documents), use `store_media_file()`:

```python
from backend.data.execution import ExecutionContext
from backend.util.file import store_media_file
from backend.util.type import MediaFileType

async def run(
    self,
    input_data: Input,
    *,
    execution_context: ExecutionContext,
    **kwargs,
):
    # PROCESSING: Need local file path for tools like ffmpeg, MoviePy, PIL
    local_path = await store_media_file(
        file=input_data.video,
        execution_context=execution_context,
        return_format="for_local_processing",
    )

    # EXTERNAL API: Need base64 content for APIs like Replicate, OpenAI
    image_b64 = await store_media_file(
        file=input_data.image,
        execution_context=execution_context,
        return_format="for_external_api",
    )

    # OUTPUT: Return to user/next block (auto-adapts to context)
    result = await store_media_file(
        file=generated_url,
        execution_context=execution_context,
        return_format="for_block_output",
    )
    yield "image_url", result
```

**File handling patterns:**

- **PROCESSING**: Use `"for_local_processing"` when you need a local file path for tools like ffmpeg, MoviePy, PIL
- **EXTERNAL API**: Use `"for_external_api"` when sending content to APIs like Replicate or OpenAI (returns base64 data URI)
- **OUTPUT**: Use `"for_block_output"` to return results - this automatically adapts: `workspace://` in CoPilot, data URI in graphs

**Return format options:**
- `"for_local_processing"` - Local file path for processing tools
- `"for_external_api"` - Data URI for external APIs needing base64
- `"for_block_output"` - **Always use for outputs** - automatically picks best format

## Testing Your Block

```bash
# Run all block tests
poetry run pytest backend/blocks/test/test_block.py -xvs

# Test specific block
poetry run pytest 'backend/blocks/test/test_block.py::test_available_blocks[MyBlock]' -xvs
```

## Integration Checklist

- [ ] Add provider to `ProviderName` in `backend/integrations/providers.py` if using that enum in credentials; SDK integrations can register names through `ProviderBuilder`
- [ ] Define credentials with `_auth.py` helpers or the SDK provider configuration, and register the description and supported auth types in `_config.py`
- [ ] Implement block class with Input/Output schemas
- [ ] Generate the block ID (a version 4 UUID) once and paste it in as a string
- [ ] Declare the block's effect with `effect=BlockEffect.…`
- [ ] Declare what it does with the person it runs for with `person_use = PersonUse.…`; until then, experts that a team owns can't use it ([how to choose](new_blocks.md#what-belongs-to-the-person))
- [ ] Choose appropriate block categories
- [ ] Implement `async run()` method
- [ ] Handle errors with `BlockInputError`/`BlockExecutionError` (don't wrap in try/except)
- [ ] Add test configuration (inline `test_input`/`test_output` and/or standalone `{name}_test.py`)
- [ ] Add integration icon PNG at `frontend/public/integrations/{provider_name}.png`
- [ ] Run `cd autogpt_platform/backend && poetry run python scripts/generate_block_docs.py` to generate docs
- [ ] Test the block
- [ ] Document any special requirements

## Example Blocks for Reference

- **Simple API**: `/backend/blocks/firecrawl/` - Basic API key authentication
- **OAuth + API**: `/backend/blocks/linear/` - OAuth and API key support
- **Webhooks**: `/backend/blocks/exa/` - Includes webhook manager

Study these examples to understand different patterns and approaches for building blocks. [Build your own Blocks](new_blocks.md#copy-the-closest-example) has one for each kind of integration.
