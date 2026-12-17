import { verifyGitHubSignature } from "./crypto";
import type { Deps, Env } from "./env";
import { markDirty } from "./store";

interface PullRequestEvent {
  action?: string;
  repository?: { full_name?: string };
  pull_request?: { merged?: boolean; user?: { id?: number } };
}

// GitHub's pull_request webhook. It only marks the author's link for a
// recount; the cron does the rest, so a delivery costs one signature check
// and at most one write.
export async function handleWebhook(request: Request, env: Env, deps: Deps): Promise<Response> {
  const body = await request.arrayBuffer();
  const signature = request.headers.get("X-Hub-Signature-256");
  if (!(await verifyGitHubSignature(env.GITHUB_WEBHOOK_SECRET, body, signature))) {
    return new Response("Bad signature", { status: 401 });
  }

  const event = request.headers.get("X-GitHub-Event");
  if (event === "ping") return new Response("pong");
  if (event !== "pull_request") return new Response(null, { status: 204 });

  let payload: PullRequestEvent;
  try {
    payload = JSON.parse(new TextDecoder().decode(body)) as PullRequestEvent;
  } catch {
    return new Response("Bad JSON", { status: 400 });
  }

  if (payload.repository?.full_name?.toLowerCase() !== env.GITHUB_REPO.toLowerCase()) {
    return new Response(null, { status: 204 });
  }
  const merged = payload.action === "closed" && payload.pull_request?.merged === true;
  const countsChanged = payload.action === "opened" || merged;
  const authorId = payload.pull_request?.user?.id;
  if (countsChanged && typeof authorId === "number") await markDirty(env, authorId, deps.now(), merged);
  return new Response(null, { status: 204 });
}
