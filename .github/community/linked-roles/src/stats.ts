import { tokensMatch } from "./crypto";
import { DAY, type Deps, type Env } from "./env";
import { readStats } from "./store";

const WINDOW_DAYS = 90;

// Totals for the KPI collector, behind a bearer token. No account ids.
export async function handleStats(request: Request, env: Env, deps: Deps): Promise<Response> {
  const header = request.headers.get("Authorization") ?? "";
  const presented = header.startsWith("Bearer ") ? header.slice("Bearer ".length) : "";
  if (!presented || !(await tokensMatch(presented, env.STATS_TOKEN))) {
    return new Response("Unauthorized", { status: 401, headers: { "WWW-Authenticate": "Bearer" } });
  }
  const now = deps.now();
  const stats = await readStats(env, now - WINDOW_DAYS * DAY);
  return Response.json(
    { generated_at: new Date(now).toISOString(), window_days: WINDOW_DAYS, ...stats },
    { headers: { "Cache-Control": "no-store" } },
  );
}
