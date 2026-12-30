"""One-off Graphiti / FalkorDB migrations.

Migrations here are Cypher operations on the per-user FalkorDB graphs.
They are NOT Prisma migrations and do NOT participate in
``uv run prisma migrate``. Run each script manually via
``uv run python -m backend.copilot.graphiti.migrations.<name>``.
In a backend container, which has no uv, leave out ``uv run``.

Each migration MUST be idempotent — re-running it on an already-migrated
database is a no-op.
"""
