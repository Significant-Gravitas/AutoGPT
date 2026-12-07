# Paid usage reset support

After resolving a card-payment reversal with the customer, a platform admin
can send `POST /api/copilot/admin/rate_limit/clear_card_reset_block` with
a JSON body containing the customer's `user_id`. The response's `cleared`
count shows how many reversed grants were blocking card purchases. This
preserves payment history and the usage resets already granted.

The application log records the cleared count and the SHA-256 hashes of the
admin and customer IDs. Hash a known ID to match it against the log.
