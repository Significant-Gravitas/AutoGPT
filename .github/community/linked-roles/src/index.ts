import { log, type Deps, type Env } from "./env";
import { discordCallback, githubCallback, startFlow } from "./link";
import { handleLinkState } from "./linkstate";
import { errorPage, landingPage, notFoundPage, privacyPage } from "./pages";
import { CLEAR_SESSION_COOKIE } from "./session";
import { handleStats } from "./stats";
import { runCron } from "./sync";
import { handleWebhook } from "./webhook";

function liveDeps(): Deps {
  return { fetch: (input, init) => fetch(input, init), now: () => Date.now() };
}

function methodNotAllowed(allow: string): Response {
  return new Response("Method not allowed", { status: 405, headers: { Allow: allow } });
}

export async function handleRequest(request: Request, env: Env, deps: Deps): Promise<Response> {
  const { pathname } = new URL(request.url);
  try {
    if (pathname === "/github/webhook") {
      return request.method === "POST" ? await handleWebhook(request, env, deps) : methodNotAllowed("POST");
    }
    if (pathname === "/link-state") {
      return request.method === "POST" ? await handleLinkState(request, env) : methodNotAllowed("POST");
    }
    if (request.method !== "GET" && request.method !== "HEAD") return methodNotAllowed("GET, HEAD");
    switch (pathname) {
      case "/":
        return landingPage(env);
      case "/link":
        return await startFlow(env, deps, "link");
      case "/linked-role":
        return await startFlow(env, deps, "linked_role");
      case "/unlink":
        return await startFlow(env, deps, "unlink");
      case "/discord/callback":
        return await discordCallback(request, env, deps);
      case "/github/callback":
        return await githubCallback(request, env, deps);
      case "/privacy":
        return privacyPage(env);
      case "/stats":
        return await handleStats(request, env, deps);
      default:
        return notFoundPage(env);
    }
  } catch (error) {
    log("request_failed", { path: pathname, error: error instanceof Error ? error.message : String(error) });
    return errorPage(env, pathname.endsWith("/callback") ? CLEAR_SESSION_COOKIE : undefined);
  }
}

export default {
  fetch(request, env) {
    return handleRequest(request, env, liveDeps());
  },
  scheduled(_controller, env, ctx) {
    ctx.waitUntil(runCron(env, liveDeps()));
  },
} satisfies ExportedHandler<Env>;
