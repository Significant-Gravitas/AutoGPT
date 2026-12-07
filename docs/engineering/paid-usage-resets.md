# Paid usage reset support

Refunds never remove allowance that a reset already granted. A full refund
or lost dispute on a granted card reset blocks new card resets for that
account. An open dispute pauses new card resets until Stripe closes it.
Credit-paid resets remain available when the balance covers the price.

After resolving a card-payment reversal with the customer, a platform admin
can send `POST /api/copilot/admin/rate_limit/clear_card_reset_block` with
a JSON body containing the customer's `user_id`. The response's `cleared`
count shows how many reversed grants were blocking card purchases. This
preserves payment history and the usage resets already granted.

The application log records the cleared count and the SHA-256 hashes of the
admin and customer IDs. Hash a known ID to match it against the log.

## Verify the launch configuration in a test environment

For the disposable hosted journey, run
`python .github/scripts/hosted_journeys_env.py --billing-clock` and use the
resulting environment with the test Stripe service and an onboarded test
account. The test launch flag uses `{"live_from":1767225600}` (2026-01-01
at 00:00 UTC). The flag parser rejects date values before 2026.

Before turning on the production launch flag, use an onboarded Pro user
with a Stripe test subscription. Exercise a credit-paid reset and a card
reset with insufficient credits. Confirm that the webhook and the return
page grant the card purchase just once. Verify that a full refund blocks
new card resets without removing the granted allowance, and that clearing
the resolved block restores the card offer.
