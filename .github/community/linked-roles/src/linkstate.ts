import { tokensMatch } from "./crypto";
import type { Env } from "./env";
import { isLinked } from "./store";

// The body is one small JSON object; anything bigger is refused unread.
const MAX_BODY_BYTES = 256;

function unauthorized(): Response {
  return new Response("Unauthorized", { status: 401, headers: { "WWW-Authenticate": "Bearer" } });
}

function badRequest(): Response {
  return new Response("Bad request", { status: 400 });
}

// Says whether a GitHub account has linked, for the workflow that comments
// when a contributor reaches five merged PRs. Behind its own bearer token.
// The id comes in a POST body so it stays out of request logs. The answer
// is yes or no, nothing about the member's Discord account or roles.
export async function handleLinkState(request: Request, env: Env): Promise<Response> {
  const header = request.headers.get("Authorization") ?? "";
  const presented = header.startsWith("Bearer ") ? header.slice("Bearer ".length) : "";
  if (!presented || !env.LINK_STATE_TOKEN || !(await tokensMatch(presented, env.LINK_STATE_TOKEN))) {
    return unauthorized();
  }

  const text = await request.text();
  if (text.length > MAX_BODY_BYTES) return badRequest();
  let githubId: unknown;
  try {
    githubId = (JSON.parse(text) as { github_id?: unknown } | null)?.github_id;
  } catch {
    return badRequest();
  }
  if (typeof githubId !== "number" || !Number.isSafeInteger(githubId) || githubId < 1) return badRequest();

  return Response.json({ linked: await isLinked(env, githubId) }, { headers: { "Cache-Control": "no-store" } });
}
