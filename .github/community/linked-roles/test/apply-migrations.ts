import { applyD1Migrations } from "cloudflare:test";
import { env } from "cloudflare:workers";

// Setup files can run more than once; this applies only migrations that
// haven't been applied yet.
await applyD1Migrations(env.DB, env.TEST_MIGRATIONS);
