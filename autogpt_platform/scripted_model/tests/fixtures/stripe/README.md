# Stripe response schema

`spec3.json.gz` is a gzip copy of Stripe's OpenAPI document for
`2025-02-24.acacia`. The uncompressed SHA-256 is
`1199cc3c55746cb73b7be5c67b6e41f9b30b6ac428ca6c6d5ac904fa0f7b6acd`.
[Upstream spec at commit 5a411d0](https://raw.githubusercontent.com/stripe/openapi/5a411d0d1e527229cdb4d6633197ab8009899ce6/openapi/spec3.json)

When the platform bumps stripe-python, select a commit in `stripe/openapi`
whose `info.version` matches the SDK's pinned API version. Replace the
fixture with a gzip copy of that commit's `openapi/spec3.json` (e.g.
`gzip -n -9 -c spec3.json > spec3.json.gz`), update the link and digest
above, then run `tests/test_fake_stripe.py`. The suite reads the fixture
locally. Stripe's MIT license is included alongside it.
