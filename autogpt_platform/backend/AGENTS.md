# Backend

This file provides guidance to coding agents when working with the backend.

## Essential Commands

To run something with Python package dependencies you MUST use `uv run ...`.

```bash
# Install dependencies
uv sync

# Run database migrations
uv run prisma migrate dev

# Start all services (database, redis, rabbitmq, clamav)
docker compose up -d

# Run the backend as a whole
uv run app

# Run tests
uv run test

# Run specific test
uv run pytest path/to/test_file.py::test_function_name

# Run block tests (tests that validate all blocks work correctly)
uv run pytest backend/blocks/test/test_block.py -xvs

# Run tests for a specific block (e.g., GetCurrentTimeBlock)
uv run pytest 'backend/blocks/test/test_block.py::test_available_blocks[GetCurrentTimeBlock]' -xvs

# Lint and format
# prefer format if you want to just "fix" it and only get the errors that can't be autofixed
uv run format  # Black + isort
uv run lint    # ruff
```

More details can be found in @TESTING.md

### Dependencies

- Add or remove packages with `uv add` and `uv remove`. After you edit `pyproject.toml` yourself, run `uv lock`. Commit `uv.lock` with it. CI installs with `--locked`, which fails when the two don't fit.
- `backend/uv.lock` also covers what `autogpt_libs` needs, so a change in `autogpt_libs/pyproject.toml` needs `uv lock` in both projects.
- On a merge conflict in `uv.lock`, take the file from `dev` and run `uv lock`. Never merge it by hand.
- `uv sync` removes packages that aren't in `uv.lock`, such as ones you installed with `uv pip install`.
- When a new `prisma` version is installed, run `uv run prisma generate` again.
- To stop something you started with `uv run`, use a plain `kill`, which uv passes on. `kill -9` leaves the program running.
- The backend's image has no uv. In a container, leave out `uv run`: `python -m backend.…`, `memory-schedule-backfill`.

### Creating/Updating Snapshots

When you first write a test or when the expected output changes:

```bash
uv run pytest path/to/test.py --snapshot-update
```

⚠️ **Important**: Always review snapshot changes before committing! Use `git diff` to verify the changes are expected.

## Architecture

- **API Layer**: FastAPI with REST and WebSocket endpoints
- **Database**: PostgreSQL with Prisma ORM, includes pgvector for embeddings
- **Queue System**: RabbitMQ for async task processing
- **Execution Engine**: Separate executor service processes agent workflows
- **Authentication**: JWT-based with Supabase integration
- **Security**: Cache protection middleware prevents sensitive data caching in browsers/proxies

## Code Style

- **Top-level imports only** — no local/inner imports (lazy imports only for heavy optional deps like `openpyxl`)
- **Absolute imports** — use `from backend.module import ...` for cross-package imports. Single-dot relative (`from .sibling import ...`) is acceptable for sibling modules within the same package (e.g., blocks). Avoid double-dot relative imports (`from ..parent import ...`) — use the absolute path instead
- **No duck typing** — no `hasattr`/`getattr`/`isinstance` for type dispatch; use typed interfaces/unions/protocols
- **Pydantic models** over dataclass/namedtuple/dict for structured data
- **Field descriptions** — one or two lines; anything longer belongs in a doc, not a schema
- **No linter suppressors** — no `# type: ignore`, `# noqa`, `# pyright: ignore`; fix the type/code
- **No code nothing uses** — `uv run dead-code` (in CI's lint job) fails on a function, method or class that vulture finds unused and `dead-code-baseline.txt` does not list: delete it, give `[tool.vulture]` in `pyproject.toml` the name or decorator of a hook something calls at run time, or, when its caller lands in a later PR of your stack, run `uv run dead-code --update` and commit the baseline
- **List comprehensions** over manual loop-and-append
- **Early return** — guard clauses first, avoid deep nesting
- **No functions that exist only to hold a block** — a helper whose only job is wrapping one statement (e.g. a `try` inside a `with`) adds a signature and a call site without removing complexity; inline it
- **f-strings vs printf syntax in log statements** — Use `%s` for deferred interpolation in `debug` statements, f-strings elsewhere for readability: `logger.debug("Processing %s items", count)`, `logger.info(f"Processing {count} items")`
- **Verify the alert path for new logs/metrics** — a log line or metric only alerts someone if something is listening; check the receiving integration's configured level rather than assuming, and for a metric, know which alert rule watches it or accept that nothing does
- **Sanitize error paths** — `os.path.basename()` in error messages to avoid leaking directory structure
- **TOCTOU awareness** — avoid check-then-act patterns for file access and credit charging
- **`Security()` vs `Depends()`** — use `Security()` for auth deps to get proper OpenAPI security spec
- **Redis pipelines** — `transaction=True` for atomicity on multi-step operations
- **A loop stopped by a cancel checks for a dropped one** — a loop that runs until it's cancelled and awaits a network call calls `raise_a_dropped_cancel()` (`backend/util/dropped_cancel.py`) at the top of each turn and runs in its own task, unless whatever stops it cancels it again when it outlives the first cancel, as the voice relay's `waits.stop` does. A call can swallow the cancel that stops it (an httpx request opening a connection on anyio before 4.16, a Redis command on Python 3.11), and a stopper that waits for the loop, as one that frees a lease or lock after it must, then waits for ever
- **`max(0, value)` guards** — for computed values that should never be negative
- **SSE protocol** — `data:` lines for frontend-parsed events (must match Zod schema), `: comment` lines for heartbeats/status
- **File length** — keep files under ~300 lines; if a file grows beyond this, split by responsibility (e.g. extract helpers, models, or a sub-module into a new file). Never keep appending to a long file.
- **Function length** — keep functions under ~40 lines; extract named helpers when a function grows longer. Long functions are a sign of mixed concerns, not complexity.
- **Top-down ordering** — define the main/public function or class first, then the helpers it uses below. A reader should encounter high-level logic before implementation details.
- **Rate limits are documented** — a PR that adds, removes or changes a rate limit or usage cap updates `docs/platform/rate-limits.md`, and one that changes how a caller's IP address is found updates `docs/platform/client-ip.md`, in the same PR

## Testing Approach

- Uses pytest with snapshot testing for API responses
- Test files are colocated with source files (`*_test.py`)
- Mock at boundaries — mock where the symbol is **used**, not where it's **defined**
- After refactoring, update mock targets to match new module paths
- Use `AsyncMock` for async functions (`from unittest.mock import AsyncMock`)
- Parametrize near-identical tests — five tests asserting the same fact with different inputs are one `@pytest.mark.parametrize` test; a copy-pasted stack of near-identical tests is a fixture
- An absence test must be able to fail — before keeping a test that asserts something does *not* happen, make the mutation it's meant to catch and confirm the test goes red first; a test that can't fail has no power to catch a regression
- Run `backend/util/architecture*_test.py` and `backend/blocks/test/test_block.py` for every backend change, whatever you touched — each architecture file sweeps whole packages and `test_block.py` is parametrized over every block, so no diff points at them. `architecture_test.py` rejects a new file outside a `lib`/`libs` directory that imports from `dataclasses` (this repo requires pydantic for structured data); `test_block.py` is the only suite that runs every block's `test_mock` lambdas (bar those in `SKIP_BLOCK_TESTS`), which live in the block definitions rather than in test files. A new rule that reads every file goes through `_iter_backend_py_files()` and `_parsed()` in `architecture_test.py`, which read and parse each file once per session for every rule, and never changes the tree it gets

### Tests That Don't Flake

- **No tight bounds on elapsed time** — assert the outcome, and bound real time only with ~10× margin or through a clock the test advances, because a full garbage collection on a CI runner can take seconds.
- **Pin the clock for code keyed to a time window** (a rate-limit minute, a daily counter), set mid-window, because a run that crosses the boundary splits the test's calls across two windows.
- **Never patch `time.sleep`, `asyncio.sleep`, `time.time` or `time.monotonic` on the shared module**, including through `backend.x.y.asyncio.sleep` when `y` does `import asyncio`; patch a name the module bound itself (`from asyncio import sleep`) or inject the clock, because the stub reaches every coroutine in the event loop. `backend/util/architecture_test.py` refuses new ones.
- **Close what a test opens, and never call `asyncio.run` in a test** — it unsets the thread's event loop, and a client left bound to a closed loop fails a later test with `Event loop is closed`. `backend/conftest.py` fails the test that leaves an OpenAI, Anthropic or Groq client open with connections on a loop that has closed: garbage-collected later, such a client runs `aclose()` on another test's loop.
- **Test a loop stopped by a cancel with a call that drops it** — stop the loop the way its code does while `DroppedCancel` (`backend/util/testing.py`) is mid-call. Run the stopper in a task of its own and wait for it with a timeout, since a stopper that suppresses `CancelledError` would swallow a `wait_for` timeout's cancel too, and pass that task to `cancel_left_running` in a `finally`, so a regression fails its own test instead of spinning on into later ones.
- **Test a race by forcing the bad order** — to prove two concurrent calls can't both pass a check-then-act (both read "unclaimed", then both claim), patch the call the check makes so each task then waits on a shared `asyncio.Barrier(2)` before acting, with a timeout, since correct code blocks the second task. `asyncio.gather` alone switches tasks only where they await, so one task can check and act before the other checks, and the test passes with the bug still there.

### Test-Driven Development (TDD)

When fixing a bug or adding a feature, write the test **before** the implementation:

```python
# 1. Write a failing test marked xfail
@pytest.mark.xfail(reason="Bug #1234: widget crashes on empty input")
def test_widget_handles_empty_input():
    result = widget.process("")
    assert result == Widget.EMPTY_RESULT

# 2. Run it — confirm it fails (XFAIL)
# uv run pytest path/to/test.py::test_widget_handles_empty_input -xvs

# 3. Implement the fix

# 4. Remove xfail, run again — confirm it passes
def test_widget_handles_empty_input():
    result = widget.process("")
    assert result == Widget.EMPTY_RESULT
```

This catches regressions and proves the fix actually works. **Every bug fix should include a test that would have caught it.**

## Database Schema

Key models (defined in `schema.prisma`):

- `User`: Authentication and profile data
- `AgentGraph`: Workflow definitions with version control
- `AgentGraphExecution`: Execution history and results
- `AgentNode`: Individual nodes in a workflow
- `StoreListing`: Marketplace listings for sharing agents

## Environment Configuration

- **Backend**: `.env.default` (defaults) → `.env` (user overrides)

## Common Development Tasks

### Adding / editing / retiring an LLM model

Model definitions, costs, and AutoPilot routing are catalog-as-code in `backend/data/llm_registry/catalog.py` — edit the file, open a PR (catalog-only diffs may ride `hotfix/*`→`master` for incident-speed changes). The catalog is the single source: metadata and billing dicts are derived from it at import. A block-selectable model additionally needs one `LLMModel` name line in `backend/data/llm_registry/llm_models.py` (an import-time check enforces the pairing); copilot-only models need just the catalog entry. Retire a model with a catalog PR (`is_enabled: False`) plus `python -m backend.data.llm_registry.retire <slug> --replacement <slug> --yes` to migrate existing graph nodes (dry-run by default, revertable). Full reference: [Managing LLM Models](@../../docs/platform/contributing/managing-llm-models.md).

### Adding or changing a roster expert, or a marketplace skill

Both live in the skills catalog, `autogpt_platform/catalog/` (see its `README.md`): `skills/<slug>/` holds each skill package, `experts/<key>.yml` holds each roster template (persona, voice, day-one rows, preloads, routines and the ordered skills it bundles), and `release.json` binds every file to a hash (run `python tools/release.py refresh` from that folder after an edit). Merging a catalog change to `dev` publishes it to dev and production within minutes, each run by the code that environment runs, and every deploy publishes again after `prisma migrate deploy` (`uv run publish-skills-catalog`; see the catalog README's Publishing section): changed packages get a new immutable, content-addressed `SkillListingVersion`, templates are upserted by `Expert.templateKey`, and users' installed copies catch up lazily on their next turn (an unedited copy is replaced, an edited one is three-way merged with the user's side winning conflicts; see `backend/copilot/tools/skills.py`). Locally: `make load-store-agents` then `make publish-skills`, or point `SKILLS_CATALOG_PATH` at another checkout. Because the catalog is in this repository, an expert, its avatar identity and its style fixture can change in one PR.

The expert style eval (`backend/copilot/eval/style/`) reads the roster from that catalog and scores what each expert would write against its own style spec, read against a stored `baseline.json`. One artefact is required when you edit the roster, and one is recommended. The required one is a reference fixture, `backend/copilot/eval/style/fixtures/<name>.json`, holding 27 prompts across every kind — copy a sibling and rewrite it; this costs nothing. A draft (`status: draft`, see the catalog README) gets its fixture only when it launches, because the eval leaves drafts out. The recommended one is a regenerated baseline: `uv run expert-style-eval --write-baseline`, a paid run against the live models at roughly $1-2 per expert (the twenty-four-expert run on 2026-09-18 cost $26.89, recorded as `cost_usd` in the file). It takes the whole roster and refuses `--experts`/`--kinds`, because a filtered run would store part of the set under a whole-set fingerprint. Start with `uv run expert-style-eval --dry-run`, which names the fingerprint components that moved and makes no calls -- that is where roster drift should be noticed, because no test asserts the baseline covers the current roster. Such an assertion used to exist and was removed: every expert's context embeds the rest of the roster as teammates, so adding or renaming one moves all of their fingerprints, which turned any roster edit into a full paid rescore of everyone, growing with the roster. Regenerating also moves the per-expert scored counts — turns that hit the round cap are stored as errors — so the count `runner_test.py` pins for Max needs updating to match the new file.

### Adding a new block

Read [Build your own Blocks](../../docs/platform/new_blocks.md) first. It names the tested block to copy for each kind of integration, and the rules every block has to follow. The [Block SDK Guide](../../docs/platform/block-sdk-guide.md) covers `ProviderBuilder` in more detail.

Quick steps:

1. Copy the closest example block from the guide's table into `backend/blocks/`
2. If the block uses a provider, configure it with `ProviderBuilder` in `_config.py`
3. Inherit from `Block` and define the input/output schemas with `BlockSchemaInput`, `BlockSchemaOutput` and `SchemaField`
4. Implement the async `run` method
5. Give the block a fixed ID: generate a version 4 UUID once (`python -c "import uuid; print(uuid.uuid4())"`) and paste it in as a string literal. Never compute it in code; a new ID on every start breaks every saved workflow that uses the block
6. Declare what running the block does with `effect=BlockEffect.…`; `test_block_declares_an_effect` fails a block without one
7. Declare what it does with the person it runs for with `person_use = PersonUse.…` in the class body. No test fails a block without it, but experts that a team owns can't use the block until it's there
8. Test with `uv run pytest backend/blocks/test/test_block.py -k <YourBlock>`

Note: when making many new blocks analyze the interfaces for each of these blocks and picture if they would go well together in a graph-based editor or would they struggle to connect productively?
ex: do the inputs and outputs tie well together?

#### Handling files in blocks with `store_media_file()`

When blocks need to work with files (images, videos, documents), use `store_media_file()` from `backend.util.file`. The `return_format` parameter determines what you get back:

| Format | Use When | Returns |
|--------|----------|---------|
| `"for_local_processing"` | Processing with local tools (ffmpeg, MoviePy, PIL) | Local file path, in a folder of its own (e.g., `"3f2a…/image.png"`) |
| `"for_external_api"` | Sending content to external APIs (Replicate, OpenAI) | Data URI (e.g., `"data:image/png;base64,..."`) |
| `"for_block_output"` | Returning output from your block | Smart: `workspace://` in CoPilot, data URI in graphs |

**Examples:**

```python
# INPUT: Need to process file locally with ffmpeg
local_path = await store_media_file(
    file=input_data.video,
    execution_context=execution_context,
    return_format="for_local_processing",
)
# local_path = "3f2a…/video.mp4" - resolve it with get_exec_file_path; the file keeps its own name

# INPUT: Need to send to external API like Replicate
image_b64 = await store_media_file(
    file=input_data.image,
    execution_context=execution_context,
    return_format="for_external_api",
)
# image_b64 = "data:image/png;base64,iVBORw0..." - send to API

# OUTPUT: Returning result from block
result_url = await store_media_file(
    file=generated_image_url,
    execution_context=execution_context,
    return_format="for_block_output",
)
yield "image_url", result_url
# In CoPilot: result_url = "workspace://abc123"
# In graphs:  result_url = "data:image/png;base64,..."
```

**Key points:**

- `for_block_output` is the ONLY format that auto-adapts to execution context
- Always use `for_block_output` for block outputs unless you have a specific reason not to
- Never hardcode workspace checks - let `for_block_output` handle it

### Modifying the API

1. Update route in `backend/api/features/`
2. Add/update Pydantic models in same directory
3. Write tests alongside the route file
4. Run `uv run test` to verify

## Workspace & Media Files

**Read [Workspace & Media Architecture](../../docs/engineering/workspace-media-architecture.md) when:**
- Working on CoPilot file upload/download features
- Building blocks that handle `MediaFileType` inputs/outputs
- Modifying `WorkspaceManager` or `store_media_file()`
- Debugging file persistence or virus scanning issues

Covers: `WorkspaceManager` (persistent storage with session scoping), `store_media_file()` (media normalization pipeline), and responsibility boundaries for virus scanning and persistence.

## Security Implementation

### Cache Protection Middleware

- Located in `backend/api/middleware/security.py`
- Default behavior: Disables caching for ALL endpoints with `Cache-Control: no-store, no-cache, must-revalidate, private`
- Uses an allow list approach - only explicitly permitted paths can be cached
- Cacheable paths include: static assets (`static/*`, `_next/static/*`), health checks, public store pages, documentation
- Prevents sensitive data (auth tokens, API keys, user data) from being cached by browsers/proxies
- To allow caching for a new endpoint, add it to `CACHEABLE_PATHS` in the middleware
- Applied to both main API server and external API applications
