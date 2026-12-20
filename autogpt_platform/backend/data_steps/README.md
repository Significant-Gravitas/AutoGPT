# Data steps

The parts of the organizations migrations that run in a release after the
code that needs them is in production, because each would refuse or break a
write from an older server still running while a release rolls out:

- `20261219150000_data_step_3`: the old unique keys (one per user, from before
  organizations) go, now that the keys per organization stand beside them.
- `20261219160000_data_step_4`: the tenancy checks and guard triggers, the
  required library scope key, the team foreign keys that refuse a delete, and
  the drop of the rollout's placing of unscoped workspace rows.

`prisma migrate deploy` doesn't read this folder. When a step's release comes,
its file moves into `migrations/` under a new timestamp, after a clean-up that
fills, only where still empty, what an older server wrote during the rollout.
Tests that replay a step read it here through
`backend.util.testing.moved_migration_sql`.
