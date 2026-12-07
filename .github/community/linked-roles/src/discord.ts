import { log, type Deps, type Env } from "./env";
import type { JoinOutcome } from "./store";

const API = "https://discord.com/api/v10";
const USER_AGENT = "DiscordBot (https://github.com/Significant-Gravitas/AutoGPT, 1.0)";
const AUDIT_LOG_REASON = encodeURIComponent("GitHub contributor tier");

// Discord JSON error codes this Worker acts on.
const UNKNOWN_MEMBER = 10007;
const MAX_GUILDS = 30001;
const BANNED = 40007;

export class DiscordError extends Error {
  constructor(
    readonly status: number,
    readonly code: number | null,
    what: string,
  ) {
    super(`Discord ${what} failed: HTTP ${status}${code === null ? "" : `, code ${code}`}`);
  }
}

async function errorCode(response: Response): Promise<number | null> {
  try {
    const body = await response.json<{ code?: unknown }>();
    return typeof body.code === "number" ? body.code : null;
  } catch {
    return null;
  }
}

async function failure(response: Response, what: string): Promise<DiscordError> {
  return new DiscordError(response.status, await errorCode(response), what);
}

async function discard(response: Response): Promise<void> {
  await response.body?.cancel();
}

function botHeaders(env: Env, extra: Record<string, string> = {}): Record<string, string> {
  return { Authorization: `Bot ${env.DISCORD_BOT_TOKEN}`, "User-Agent": USER_AGENT, ...extra };
}

function clientHeaders(env: Env): Record<string, string> {
  return {
    Authorization: `Basic ${btoa(`${env.DISCORD_APPLICATION_ID}:${env.DISCORD_CLIENT_SECRET}`)}`,
    "Content-Type": "application/x-www-form-urlencoded",
    "User-Agent": USER_AGENT,
  };
}

export interface DiscordToken {
  accessToken: string;
  scopes: string[];
}

export async function exchangeCode(env: Env, deps: Deps, code: string, redirectUri: string): Promise<DiscordToken> {
  const response = await deps.fetch(`${API}/oauth2/token`, {
    method: "POST",
    headers: clientHeaders(env),
    body: new URLSearchParams({ grant_type: "authorization_code", code, redirect_uri: redirectUri }).toString(),
  });
  if (!response.ok) throw await failure(response, "token exchange");
  const body = await response.json<{ access_token?: unknown; scope?: unknown }>();
  if (typeof body.access_token !== "string") throw new DiscordError(response.status, null, "token exchange");
  const scopes = typeof body.scope === "string" ? body.scope.split(" ").filter(Boolean) : [];
  return { accessToken: body.access_token, scopes };
}

// Best effort: a token that can't be revoked expires on its own.
export async function revokeToken(env: Env, deps: Deps, accessToken: string): Promise<void> {
  try {
    const response = await deps.fetch(`${API}/oauth2/token/revoke`, {
      method: "POST",
      headers: clientHeaders(env),
      body: new URLSearchParams({ token: accessToken, token_type_hint: "access_token" }).toString(),
    });
    await discard(response);
    if (!response.ok) log("discord_revoke_failed", { status: response.status });
  } catch (error) {
    log("discord_revoke_failed", { error: String(error) });
  }
}

export async function currentUserId(deps: Deps, accessToken: string): Promise<string> {
  const response = await deps.fetch(`${API}/users/@me`, {
    headers: { Authorization: `Bearer ${accessToken}`, "User-Agent": USER_AGENT },
  });
  if (!response.ok) throw await failure(response, "user read");
  const body = await response.json<{ id?: unknown }>();
  if (typeof body.id !== "string") throw new DiscordError(response.status, null, "user read");
  return body.id;
}

export interface Member {
  roles: string[];
  // True until the member passes the server's rules screen.
  pending: boolean;
  // When they joined the server, in milliseconds. Null if Discord didn't say.
  joinedAt: number | null;
}

// Null when the user isn't in the server.
export async function getMember(env: Env, deps: Deps, userId: string): Promise<Member | null> {
  const response = await deps.fetch(`${API}/guilds/${env.DISCORD_GUILD_ID}/members/${userId}`, {
    headers: botHeaders(env),
  });
  if (response.status === 404) {
    const code = await errorCode(response);
    if (code === UNKNOWN_MEMBER) return null;
    throw new DiscordError(404, code, "member read");
  }
  if (!response.ok) throw await failure(response, "member read");
  const body = await response.json<{ roles?: unknown; pending?: unknown; joined_at?: unknown }>();
  const roles = Array.isArray(body.roles) ? body.roles.filter((role): role is string => typeof role === "string") : [];
  const joinedAt = typeof body.joined_at === "string" ? Date.parse(body.joined_at) : Number.NaN;
  return { roles, pending: body.pending === true, joinedAt: Number.isFinite(joinedAt) ? joinedAt : null };
}

async function changeRole(env: Env, deps: Deps, method: "PUT" | "DELETE", userId: string, roleId: string) {
  const response = await deps.fetch(`${API}/guilds/${env.DISCORD_GUILD_ID}/members/${userId}/roles/${roleId}`, {
    method,
    headers: botHeaders(env, { "X-Audit-Log-Reason": AUDIT_LOG_REASON }),
  });
  if (!response.ok) throw await failure(response, method === "PUT" ? "role add" : "role removal");
  await discard(response);
}

export function addRole(env: Env, deps: Deps, userId: string, roleId: string): Promise<void> {
  return changeRole(env, deps, "PUT", userId, roleId);
}

export function removeRole(env: Env, deps: Deps, userId: string, roleId: string): Promise<void> {
  return changeRole(env, deps, "DELETE", userId, roleId);
}

// Adds the user to the server with their own `guilds.join` token. The bot
// needs Create Invite.
export async function joinGuild(env: Env, deps: Deps, userId: string, accessToken: string): Promise<JoinOutcome> {
  const response = await deps.fetch(`${API}/guilds/${env.DISCORD_GUILD_ID}/members/${userId}`, {
    method: "PUT",
    headers: botHeaders(env, { "Content-Type": "application/json" }),
    body: JSON.stringify({ access_token: accessToken }),
  });
  if (response.status === 201) {
    await discard(response);
    return "joined";
  }
  if (response.status === 204 || response.status === 200) {
    await discard(response);
    return "already_member";
  }
  const code = await errorCode(response);
  if (code === BANNED) return "banned";
  if (code === MAX_GUILDS) return "guild_limit";
  log("discord_join_failed", { status: response.status, code });
  return "error";
}

export interface RoleConnection {
  platform_name: string;
  platform_username?: string;
  metadata: Record<string, string>;
}

export async function writeRoleConnection(
  env: Env,
  deps: Deps,
  accessToken: string,
  connection: RoleConnection,
): Promise<void> {
  const response = await deps.fetch(`${API}/users/@me/applications/${env.DISCORD_APPLICATION_ID}/role-connection`, {
    method: "PUT",
    headers: { Authorization: `Bearer ${accessToken}`, "Content-Type": "application/json", "User-Agent": USER_AGENT },
    body: JSON.stringify(connection),
  });
  if (!response.ok) throw await failure(response, "role connection write");
  await discard(response);
}
