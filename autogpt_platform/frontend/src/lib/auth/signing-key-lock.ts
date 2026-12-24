import { authDbPool } from "./auth-db-pool";

const LOCK_NAME = "better-auth:signing-key-rotation";

/**
 * Runs `fn` while holding a Postgres advisory lock, so only one frontend
 * process at a time makes or retires signing keys. Without it, every instance
 * a deploy starts would make its own key, and the backend refuses new key IDs
 * for 30 s after each fetch of the key set.
 *
 * The lock holds one connection from the shared auth pool while `fn` reads and
 * writes keys through others from the same pool.
 */
export async function withSigningKeyLock<T>(fn: () => Promise<T>): Promise<T> {
  const client = await authDbPool.connect();
  try {
    await client.query("BEGIN");
    await client.query("SET LOCAL lock_timeout = '15s'");
    await client.query(
      "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
      [LOCK_NAME],
    );
    const result = await fn();
    await client.query("COMMIT");
    return result;
  } catch (error) {
    await client.query("ROLLBACK").catch(() => undefined);
    throw error;
  } finally {
    client.release();
  }
}
