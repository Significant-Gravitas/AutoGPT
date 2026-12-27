import { base64UrlJson, seal, signRs256, unseal } from "./crypto";
import { log, type Deps, type Env } from "./env";
import { getAppToken, putAppToken } from "./store";

const API = "https://api.github.com";
const USER_AGENT = "autogpt-linked-roles";
const INSTALLATION_TOKEN = "github_installation";
const TOKEN_PURPOSE = "app-token-v1";

export class GitHubError extends Error {
  constructor(
    readonly status: number,
    what: string,
  ) {
    super(`GitHub ${what} failed: HTTP ${status}`);
  }
}

function apiHeaders(token: string): Record<string, string> {
  return {
    Accept: "application/vnd.github+json",
    Authorization: `Bearer ${token}`,
    "User-Agent": USER_AGENT,
    "X-GitHub-Api-Version": "2022-11-28",
  };
}

export interface GitHubUser {
  id: number;
  login: string;
}

function parseUser(body: { id?: unknown; login?: unknown }, status: number, what: string): GitHubUser {
  if (typeof body.id !== "number" || typeof body.login !== "string") throw new GitHubError(status, what);
  return { id: body.id, login: body.login };
}

// The GitHub App's user sign-in, with PKCE. The token only identifies the
// member. Once `authenticatedUser` has read who they are, the Worker asks
// GitHub to revoke it. A failed attempt is only logged, and the token then
// stays valid until it expires, eight hours after sign-in with the GitHub
// App's token expiry on, as the README's setup asks.
export async function exchangeUserCode(
  env: Env,
  deps: Deps,
  code: string,
  codeVerifier: string,
  redirectUri: string,
): Promise<string> {
  const response = await deps.fetch("https://github.com/login/oauth/access_token", {
    method: "POST",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/x-www-form-urlencoded",
      "User-Agent": USER_AGENT,
    },
    body: new URLSearchParams({
      client_id: env.GITHUB_APP_CLIENT_ID,
      client_secret: env.GITHUB_CLIENT_SECRET,
      code,
      redirect_uri: redirectUri,
      code_verifier: codeVerifier,
    }).toString(),
  });
  if (!response.ok) throw new GitHubError(response.status, "sign-in exchange");
  const body = await response.json<{ access_token?: unknown }>();
  if (typeof body.access_token !== "string") throw new GitHubError(response.status, "sign-in exchange");
  return body.access_token;
}

export async function authenticatedUser(deps: Deps, userToken: string): Promise<GitHubUser> {
  const response = await deps.fetch(`${API}/user`, { headers: apiHeaders(userToken) });
  if (!response.ok) throw new GitHubError(response.status, "user read");
  return parseUser(await response.json(), response.status, "user read");
}

// Best effort: the link doesn't depend on it.
export async function revokeUserToken(env: Env, deps: Deps, userToken: string): Promise<void> {
  try {
    const response = await deps.fetch(`${API}/applications/${env.GITHUB_APP_CLIENT_ID}/token`, {
      method: "DELETE",
      headers: {
        Accept: "application/vnd.github+json",
        Authorization: `Basic ${btoa(`${env.GITHUB_APP_CLIENT_ID}:${env.GITHUB_CLIENT_SECRET}`)}`,
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
        "X-GitHub-Api-Version": "2022-11-28",
      },
      body: JSON.stringify({ access_token: userToken }),
    });
    if (!response.ok) log("github_token_revoke_failed", { status: response.status });
  } catch (error) {
    log("github_token_revoke_failed", { error: String(error) });
  }
}

// Null when the account no longer exists.
export async function userById(deps: Deps, token: string, id: number): Promise<GitHubUser | null> {
  const response = await deps.fetch(`${API}/user/${id}`, { headers: apiHeaders(token) });
  if (response.status === 404) return null;
  if (!response.ok) throw new GitHubError(response.status, "user lookup");
  return parseUser(await response.json(), response.status, "user lookup");
}

async function searchCount(deps: Deps, token: string, query: string): Promise<number> {
  const response = await deps.fetch(`${API}/search/issues?q=${encodeURIComponent(query)}&per_page=1`, {
    headers: apiHeaders(token),
  });
  if (!response.ok) throw new GitHubError(response.status, "search");
  const body = await response.json<{ total_count?: unknown }>();
  if (typeof body.total_count !== "number") throw new GitHubError(response.status, "search");
  return body.total_count;
}

export interface PrCounts {
  opened: number;
  merged: number;
}

// All PRs the account authored in the repo: any state, any base branch, all
// time.
export async function countPrs(deps: Deps, token: string, repo: string, login: string): Promise<PrCounts> {
  const query = `repo:${repo} is:pr author:${login}`;
  const [opened, merged] = await Promise.all([
    searchCount(deps, token, query),
    searchCount(deps, token, `${query} is:merged`),
  ]);
  return { opened, merged };
}

async function appJwt(env: Env, now: number): Promise<string> {
  // Backdated a minute for clock drift; GitHub allows at most ten minutes.
  const issuedAt = Math.floor(now / 1000) - 60;
  const unsigned = `${base64UrlJson({ alg: "RS256", typ: "JWT" })}.${base64UrlJson({
    iat: issuedAt,
    exp: issuedAt + 9 * 60,
    iss: env.GITHUB_APP_CLIENT_ID,
  })}`;
  return `${unsigned}.${await signRs256(env.GITHUB_APP_PRIVATE_KEY, unsigned)}`;
}

// The installation token is cached in D1, encrypted, and re-minted only when
// less than `minRemainingMs` of it is left, so the RSA signature (the most
// expensive thing the Worker does) happens about once an hour.
export async function installationToken(env: Env, deps: Deps, minRemainingMs: number): Promise<string> {
  const now = deps.now();
  const cached = await getAppToken(env, INSTALLATION_TOKEN);
  if (cached && cached.expires_at - now >= minRemainingMs) {
    const token = await unseal(env.TOKEN_ENC_KEY, TOKEN_PURPOSE, cached.value_enc);
    if (token !== null) return token;
  }

  const response = await deps.fetch(`${API}/app/installations/${env.GITHUB_APP_INSTALLATION_ID}/access_tokens`, {
    method: "POST",
    headers: apiHeaders(await appJwt(env, now)),
  });
  if (!response.ok) throw new GitHubError(response.status, "installation token");
  const body = await response.json<{ token?: unknown; expires_at?: unknown }>();
  const expiresAt = typeof body.expires_at === "string" ? Date.parse(body.expires_at) : Number.NaN;
  if (typeof body.token !== "string" || Number.isNaN(expiresAt)) {
    throw new GitHubError(response.status, "installation token");
  }
  await putAppToken(env, INSTALLATION_TOKEN, await seal(env.TOKEN_ENC_KEY, TOKEN_PURPOSE, body.token), expiresAt);
  return body.token;
}
