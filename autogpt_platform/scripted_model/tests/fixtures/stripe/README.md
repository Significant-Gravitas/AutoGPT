# Stripe response schema

`spec3.json.gz` is a gzip copy of Stripe's OpenAPI document for
`2026-12-16.endive`. The uncompressed SHA-256 is
`7f66515eac9a601c2f225668e855618191ee680aee6a711c33dfeed5e5b62777`.
[Upstream spec at commit 900f92c](https://raw.githubusercontent.com/stripe/openapi/900f92cf551018fb93f1151eb710e43f2442c529/latest/openapi.spec3.json)

When the platform bumps stripe-python, select a commit in `stripe/openapi`
whose `info.version` matches the SDK's pinned API version. Replace the
fixture with a gzip copy of that commit's `latest/openapi.spec3.json` (e.g.
`gzip -n -9 -c openapi.spec3.json > spec3.json.gz`; Stripe stopped updating
`openapi/spec3.json` after 2026-09-30), update the link and digest
above, then run `tests/test_fake_stripe.py`. The suite reads the fixture
locally. Stripe's MIT license is included alongside it.
