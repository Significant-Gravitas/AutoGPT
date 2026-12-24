---
description: What to check before you ask for a review of your AutoGPT pull request, with the test, format and lint commands for the backend and the frontend.
layout:
  description:
    visible: false
---

# Development checklist

Go through this list before you ask for a review.

## Tests

- [ ] You added or updated tests for your change. A bug fix comes with a test that fails without the fix.
- [ ] The tests pass.

For the backend, run these from `autogpt_platform/backend`. `poetry run test` runs the whole suite and needs Docker running.

```bash
poetry run test
poetry run pytest path/to/test_file.py::test_function_name
```

If you run only some of the backend tests, also run the ones that check the whole backend, whatever you changed:

```bash
poetry run pytest backend/util/architecture*_test.py
poetry run pytest backend/blocks/test/test_block.py -xvs
```

For the frontend, run these from `autogpt_platform/frontend`. The first one generates the API client, which isn't in the repository, so run it once and again whenever the backend's API changes.

```bash
pnpm generate:api
pnpm test:unit
```

[Running tests](testing.md) covers the Playwright end-to-end tests and the tests CI runs.

## Formatting and lint

- [ ] Formatting, lint and type checks pass.

For the backend, from `autogpt_platform/backend`:

```bash
poetry run format
poetry run lint
```

For the frontend, from `autogpt_platform/frontend`, in this order:

```bash
pnpm format
pnpm lint
pnpm types
```

Fix what they report rather than adding a comment that suppresses the check.

## Docs

- [ ] If your change alters behaviour that the docs describe, you updated those pages in the same pull request.
- [ ] If you added or changed a block, you regenerated the block docs by running `poetry run python scripts/generate_block_docs.py` from `autogpt_platform/backend`. CI fails when they're out of date.

## The pull request

- [ ] You filled in the [pull request template](https://github.com/Significant-Gravitas/AutoGPT/blob/dev/.github/PULL_REQUEST_TEMPLATE.md), including **Agents and large language models used**.
- [ ] It holds only the changes its purpose needs: no unrelated fixes, refactors or formatting.
- [ ] You understand every line and can explain it, including code an AI tool wrote.
