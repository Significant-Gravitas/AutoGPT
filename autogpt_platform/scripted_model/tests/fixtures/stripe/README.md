# Stripe response schema

`spec3.json.gz` is a gzip copy of Stripe's OpenAPI document for
`2026-11-18.endive`. The uncompressed SHA-256 is
`e1fd0c9ed163b6ec53594ac30d60b251d7cef5a0ee911760bc89cdceafbe227b`.
[Upstream spec at commit 0f6d4df](https://raw.githubusercontent.com/stripe/openapi/0f6d4dfafe157c10df393ce8a27d00b186ab3955/latest/openapi.spec3.json)

When the platform bumps stripe-python, select a commit in `stripe/openapi`
whose `info.version` matches the SDK's pinned API version. Replace the
fixture with a gzip copy of that commit's `latest/openapi.spec3.json` (e.g.
`gzip -n -9 -c openapi.spec3.json > spec3.json.gz`; Stripe stopped updating
`openapi/spec3.json` after 2026-09-30), update the link and digest
above, then run `tests/test_fake_stripe.py`. The suite reads the fixture
locally. Stripe's MIT license is included alongside it.
