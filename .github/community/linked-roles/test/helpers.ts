import { env as testEnv } from "cloudflare:workers";
import { bytesToBase64Url, base64UrlToBytes } from "../src/crypto";
import { HOUR, type Deps, type Env } from "../src/env";
import { handleRequest } from "../src/index";
import type { LinkRow } from "../src/store";

export const ORIGIN = "https://roles.test";
export const GUILD_ID = "guild-1";
export const APP_ID = "app-1";
export const BADGE_ROLE = "role-badge";
export const INSTALLATION_ID = "77";
export const CLIENT_ID = "Iv1.client";

export const TIER_ROWS = [
  { role_id: "role-opened", name: "PR Opened", min_opened: 1, min_merged: 0 },
  { role_id: "role-merged", name: "PR Merged", min_opened: 1, min_merged: 1 },
  { role_id: "role-merged-5", name: "5 Merged PRs", min_opened: 1, min_merged: 5 },
  { role_id: "role-merged-10", name: "10 Merged PRs", min_opened: 1, min_merged: 10 },
  { role_id: "role-merged-25", name: "25+ Merged PRs", min_opened: 1, min_merged: 25 },
];
export const TIER_ROLE_IDS = TIER_ROWS.map((tier) => tier.role_id);

function toBase64(bytes: Uint8Array): string {
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary);
}

export function randomKey(): string {
  return toBase64(crypto.getRandomValues(new Uint8Array(32)));
}

export function toPem(label: string, der: Uint8Array): string {
  const body = toBase64(der).replace(/(.{64})/g, "$1\n");
  return `-----BEGIN ${label}-----\n${body}\n-----END ${label}-----\n`;
}

let keyPair: Promise<CryptoKeyPair> | null = null;

export function appKeyPair(): Promise<CryptoKeyPair> {
  keyPair ??= crypto.subtle.generateKey(
    { name: "RSASSA-PKCS1-v1_5", modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: "SHA-256" },
    true,
    ["sign", "verify"],
  ) as Promise<CryptoKeyPair>;
  return keyPair;
}

export async function appPrivateKeyPem(): Promise<string> {
  const { privateKey } = await appKeyPair();
  return toPem("PRIVATE KEY", new Uint8Array((await crypto.subtle.exportKey("pkcs8", privateKey)) as ArrayBuffer));
}

export async function makeEnv(overrides: Partial<Env> = {}): Promise<Env> {
  return {
    DB: testEnv.DB,
    PUBLIC_ORIGIN: ORIGIN,
    DISCORD_APPLICATION_ID: APP_ID,
    DISCORD_GUILD_ID: GUILD_ID,
    BADGE_ROLE_ID: BADGE_ROLE,
    GITHUB_APP_CLIENT_ID: CLIENT_ID,
    GITHUB_APP_INSTALLATION_ID: INSTALLATION_ID,
    GITHUB_REPO: "Significant-Gravitas/AutoGPT",
    INVITE_URL: "https://discord.gg/invite-code",
    SYNC_BATCH_SIZE: "5",
    DISCORD_CLIENT_SECRET: "discord-client-secret",
    DISCORD_BOT_TOKEN: "discord-bot-token",
    GITHUB_CLIENT_SECRET: "github-client-secret",
    GITHUB_APP_PRIVATE_KEY: await appPrivateKeyPem(),
    GITHUB_WEBHOOK_SECRET: "webhook-secret",
    COOKIE_KEY: randomKey(),
    TOKEN_ENC_KEY: randomKey(),
    STATS_TOKEN: "stats-token",
    LINK_STATE_TOKEN: "link-state-token",
    ...overrides,
  };
}

export async function resetDb(): Promise<void> {
  await testEnv.DB.batch([
    testEnv.DB.prepare("DELETE FROM links"),
    testEnv.DB.prepare("DELETE FROM tiers"),
    testEnv.DB.prepare("DELETE FROM extra_roles"),
    testEnv.DB.prepare("DELETE FROM app_tokens"),
    testEnv.DB.prepare("DELETE FROM join_events"),
  ]);
}

export async function seedTiers(rows = TIER_ROWS): Promise<void> {
  await testEnv.DB.batch(
    rows.map((tier) =>
      testEnv.DB.prepare("INSERT INTO tiers (role_id, name, min_opened, min_merged) VALUES (?, ?, ?, ?)").bind(
        tier.role_id,
        tier.name,
        tier.min_opened,
        tier.min_merged,
      ),
    ),
  );
}

export const CONTRIBUTOR = { role_id: "role-contributor", name: "Contributor", min_opened: 1, min_merged: 5 };

export async function seedExtraRoles(rows = [CONTRIBUTOR]): Promise<void> {
  await testEnv.DB.batch(
    rows.map((extra) =>
      testEnv.DB.prepare("INSERT INTO extra_roles (role_id, name, min_opened, min_merged) VALUES (?, ?, ?, ?)").bind(
        extra.role_id,
        extra.name,
        extra.min_opened,
        extra.min_merged,
      ),
    ),
  );
}

export async function allLinks(): Promise<LinkRow[]> {
  const { results } = await testEnv.DB.prepare("SELECT * FROM links ORDER BY discord_id").all<LinkRow>();
  return results;
}

export async function insertLink(row: Partial<LinkRow> & Pick<LinkRow, "discord_id" | "github_id">, now: number) {
  const full: LinkRow = {
    github_login: `user${row.github_id}`,
    opened_prs: 0,
    merged_prs: 0,
    applied_role_id: null,
    extra_state: "[]",
    dirty_since: null,
    dirty_merge: 0,
    apply_due_at: null,
    waiting_since: null,
    linked_at: now,
    synced_at: now,
    ...row,
  };
  await testEnv.DB.prepare(
    `INSERT INTO links (discord_id, github_id, github_login, opened_prs, merged_prs, applied_role_id,
                        extra_state, dirty_since, dirty_merge, apply_due_at, waiting_since, linked_at, synced_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  )
    .bind(
      full.discord_id,
      full.github_id,
      full.github_login,
      full.opened_prs,
      full.merged_prs,
      full.applied_role_id,
      full.extra_state,
      full.dirty_since,
      full.dirty_merge,
      full.apply_due_at,
      full.waiting_since,
      full.linked_at,
      full.synced_at,
    )
    .run();
}

export interface Call {
  method: string;
  url: string;
  headers: Headers;
  body: string;
}

type Handler = (request: Request, url: URL, body: string) => Response | Promise<Response>;

// A fetch that only knows the routes the fakes register, and records every
// call. Anything else fails the test.
export class FakeNet {
  private routes: { method: string; pattern: RegExp; handler: Handler }[] = [];
  calls: Call[] = [];

  on(method: string, pattern: RegExp, handler: Handler): void {
    this.routes.unshift({ method, pattern, handler });
  }

  fetch = async (input: string, init?: RequestInit): Promise<Response> => {
    const request = new Request(input, init);
    const body = request.body ? new TextDecoder().decode(await request.clone().arrayBuffer()) : "";
    this.calls.push({ method: request.method, url: request.url, headers: request.headers, body });
    const url = new URL(request.url);
    for (const route of this.routes) {
      if (route.method === request.method && route.pattern.test(url.href)) return route.handler(request, url, body);
    }
    throw new Error(`Unexpected request: ${request.method} ${request.url}`);
  };

  count(method: string, pattern: RegExp): number {
    return this.calls.filter((call) => call.method === method && pattern.test(call.url)).length;
  }

  // Every string that left the Worker, for checking where a secret went.
  everythingSent(): string {
    return this.calls
      .map((call) => [call.url, call.body, ...[...call.headers.entries()].map(([k, v]) => `${k}: ${v}`)].join("\n"))
      .join("\n");
  }
}

export class Clock {
  constructor(public now = Date.UTC(2026, 11, 3, 12, 0, 0)) {}
  advance(ms: number): void {
    this.now += ms;
  }
}

function json(body: unknown, status = 200): Response {
  return Response.json(body, { status });
}

function bearer(request: Request): string | null {
  const header = request.headers.get("Authorization") ?? "";
  return header.startsWith("Bearer ") ? header.slice(7) : null;
}

export interface FakeMember {
  roles: string[];
  pending: boolean;
  // When they joined, in milliseconds. Members without one joined long ago.
  joinedAt?: number;
}

export const LONG_AGO = Date.UTC(2025, 0, 1);

export interface WrittenConnection {
  userId: string;
  body: { platform_name?: string; platform_username?: string; metadata?: Record<string, string> };
}

export class FakeDiscord {
  members = new Map<string, FakeMember>();
  banned = new Set<string>();
  atGuildLimit = new Set<string>();
  joinFailure: { status: number; code: number } | null = null;
  roleChangeFailure: { status: number; code: number } | null = null;
  // Roles Discord refuses to add or remove, as it does for a role ranked above the bot.
  refusedRoles = new Set<string>();
  // Roles Discord refuses to add, while it still lets the bot remove them.
  refusedAdds = new Set<string>();
  // An HTTP status for Discord to answer every member read with.
  memberReadFailure: number | null = null;
  // Runs once, after the next member read has been answered, to stand in for
  // something that happens between that read and the Worker's next step.
  afterMemberRead: ((userId: string) => Promise<void>) | null = null;
  refuseBadgeRemoval = false;
  // An HTTP status for Discord to answer every role-connection write with.
  connectionFailure: number | null = null;
  // Set by makeWorld, so members who join through the bot get the test clock's time.
  now: () => number = () => Date.now();
  connections: WrittenConnection[] = [];
  revoked = new Set<string>();
  // Every access token handed out, so tests can look for them elsewhere.
  accessTokens = new Map<string, { userId: string; scopes: string[] }>();
  private codes = new Map<string, { userId: string; scopes: string[] }>();
  private serial = 0;

  issueCode(userId: string, scopes: string[]): string {
    const code = `discord-code-${++this.serial}`;
    this.codes.set(code, { userId, scopes });
    return code;
  }

  roles(userId: string): string[] {
    return [...(this.members.get(userId)?.roles ?? [])].sort();
  }

  install(net: FakeNet): void {
    const api = "https://discord\\.com/api/v10";
    const isBot = (request: Request) => request.headers.get("Authorization") === "Bot discord-bot-token";
    const isClient = (request: Request) =>
      request.headers.get("Authorization") === `Basic ${btoa(`${APP_ID}:discord-client-secret`)}`;

    net.on("POST", new RegExp(`^${api}/oauth2/token$`), (request, _url, body) => {
      if (!isClient(request)) return json({ error: "invalid_client" }, 401);
      const form = new URLSearchParams(body);
      const grant = this.codes.get(form.get("code") ?? "");
      if (!grant || form.get("redirect_uri") !== `${ORIGIN}/discord/callback`) {
        return json({ error: "invalid_grant" }, 400);
      }
      this.codes.delete(form.get("code") ?? "");
      const accessToken = `discord-access-${++this.serial}`;
      this.accessTokens.set(accessToken, grant);
      return json({ access_token: accessToken, token_type: "Bearer", scope: grant.scopes.join(" ") });
    });

    net.on("POST", new RegExp(`^${api}/oauth2/token/revoke$`), (request, _url, body) => {
      if (!isClient(request)) return json({ error: "invalid_client" }, 401);
      this.revoked.add(new URLSearchParams(body).get("token") ?? "");
      return json({});
    });

    net.on("GET", new RegExp(`^${api}/users/@me$`), (request) => {
      const grant = this.accessTokens.get(bearer(request) ?? "");
      if (!grant || this.revoked.has(bearer(request) ?? "")) return json({ code: 0 }, 401);
      return json({ id: grant.userId, username: `discord-${grant.userId}` });
    });

    net.on("GET", new RegExp(`^${api}/guilds/${GUILD_ID}/members/([^/]+)$`), async (request, url) => {
      if (!isBot(request)) return json({ code: 0 }, 401);
      if (this.memberReadFailure !== null) return json({ code: 0 }, this.memberReadFailure);
      const userId = url.pathname.split("/").pop() ?? "";
      const member = this.members.get(userId);
      const response = member
        ? json({
            user: { id: userId },
            roles: [...member.roles],
            pending: member.pending,
            joined_at: new Date(member.joinedAt ?? LONG_AGO).toISOString(),
          })
        : json({ message: "Unknown Member", code: 10007 }, 404);
      const hook = this.afterMemberRead;
      this.afterMemberRead = null;
      if (hook) await hook(userId);
      return response;
    });

    net.on("PUT", new RegExp(`^${api}/guilds/${GUILD_ID}/members/([^/]+)$`), (request, url, body) => {
      if (!isBot(request)) return json({ code: 0 }, 401);
      const userId = url.pathname.split("/").pop() ?? "";
      const accessToken = (JSON.parse(body) as { access_token?: string }).access_token ?? "";
      const grant = this.accessTokens.get(accessToken);
      if (!grant || this.revoked.has(accessToken) || grant.userId !== userId || !grant.scopes.includes("guilds.join")) {
        return json({ code: 50025 }, 403);
      }
      if (this.joinFailure) return json({ code: this.joinFailure.code }, this.joinFailure.status);
      if (this.banned.has(userId)) return json({ message: "The user is banned from this guild", code: 40007 }, 403);
      if (this.atGuildLimit.has(userId)) return json({ message: "Maximum number of guilds reached", code: 30001 }, 400);
      if (this.members.has(userId)) return new Response(null, { status: 204 });
      this.members.set(userId, { roles: [], pending: false, joinedAt: this.now() });
      return json({ user: { id: userId }, roles: [] }, 201);
    });

    net.on("PUT", new RegExp(`^${api}/guilds/${GUILD_ID}/members/([^/]+)/roles/([^/]+)$`), (request, url) =>
      this.changeRole(request, url, "add", isBot(request)),
    );
    net.on("DELETE", new RegExp(`^${api}/guilds/${GUILD_ID}/members/([^/]+)/roles/([^/]+)$`), (request, url) =>
      this.changeRole(request, url, "remove", isBot(request)),
    );

    net.on("PUT", new RegExp(`^${api}/users/@me/applications/${APP_ID}/role-connection$`), (request, _url, body) => {
      const token = bearer(request) ?? "";
      const grant = this.accessTokens.get(token);
      if (!grant || this.revoked.has(token) || !grant.scopes.includes("role_connections.write")) {
        return json({ code: 50025 }, 401);
      }
      if (this.connectionFailure !== null) return json({ code: 0 }, this.connectionFailure);
      this.connections.push({ userId: grant.userId, body: JSON.parse(body) });
      return json(JSON.parse(body));
    });
  }

  private changeRole(request: Request, url: URL, change: "add" | "remove", authorized: boolean): Response {
    if (!authorized) return json({ code: 0 }, 401);
    if (request.headers.get("X-Audit-Log-Reason") !== "GitHub%20contributor%20tier") return json({ code: 0 }, 400);
    const parts = url.pathname.split("/");
    const roleId = parts.pop() ?? "";
    parts.pop();
    const userId = parts.pop() ?? "";
    if (this.roleChangeFailure) return json({ code: this.roleChangeFailure.code }, this.roleChangeFailure.status);
    if (this.refusedRoles.has(roleId)) return json({ message: "Missing Permissions", code: 50013 }, 403);
    if (change === "add" && this.refusedAdds.has(roleId)) return json({ message: "Missing Permissions", code: 50013 }, 403);
    if (change === "remove" && roleId === BADGE_ROLE && this.refuseBadgeRemoval) {
      return json({ message: "Invalid Role", code: 50028 }, 400);
    }
    const member = this.members.get(userId);
    if (!member) return json({ message: "Unknown Member", code: 10007 }, 404);
    if (change === "add" && !member.roles.includes(roleId)) member.roles.push(roleId);
    if (change === "remove") member.roles = member.roles.filter((role) => role !== roleId);
    return new Response(null, { status: 204 });
  }
}

export interface FakeGitHubUser {
  login: string;
  opened: number;
  merged: number;
}

export class FakeGitHub {
  users = new Map<number, FakeGitHubUser>();
  installationTokens: string[] = [];
  revokedUserTokens = new Set<string>();
  searchFailure: number | null = null;
  // Runs once, after the next search has been answered, to stand in for
  // something that happens while the Worker is counting.
  afterSearch: (() => Promise<void>) | null = null;
  private codes = new Map<string, { userId: number; challenge: string }>();
  private userTokens = new Map<string, number>();
  private serial = 0;

  constructor(private clock: Clock) {}

  issueCode(userId: number, challenge: string): string {
    const code = `github-code-${++this.serial}`;
    this.codes.set(code, { userId, challenge });
    return code;
  }

  private validInstallationToken(request: Request): boolean {
    return this.installationTokens.includes(bearer(request) ?? "");
  }

  install(net: FakeNet): void {
    net.on("POST", /^https:\/\/github\.com\/login\/oauth\/access_token$/, async (_request, _url, body) => {
      const form = new URLSearchParams(body);
      const grant = this.codes.get(form.get("code") ?? "");
      if (
        !grant ||
        form.get("client_id") !== CLIENT_ID ||
        form.get("client_secret") !== "github-client-secret" ||
        form.get("redirect_uri") !== `${ORIGIN}/github/callback`
      ) {
        return json({ error: "bad_verification_code" });
      }
      const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(form.get("code_verifier") ?? ""));
      if (bytesToBase64Url(new Uint8Array(digest)) !== grant.challenge) return json({ error: "invalid_grant" });
      // Only one exchange consumes the code, even when two read it at once.
      if (!this.codes.delete(form.get("code") ?? "")) return json({ error: "bad_verification_code" });
      const token = `github-user-token-${++this.serial}`;
      this.userTokens.set(token, grant.userId);
      return json({ access_token: token, token_type: "bearer", scope: "" });
    });

    net.on("DELETE", new RegExp(`^https://api\\.github\\.com/applications/${CLIENT_ID.replace(".", "\\.")}/token$`), (request, _url, body) => {
      if (request.headers.get("Authorization") !== `Basic ${btoa(`${CLIENT_ID}:github-client-secret`)}`) {
        return json({ message: "Bad credentials" }, 401);
      }
      const token = (JSON.parse(body) as { access_token?: string }).access_token ?? "";
      if (!this.userTokens.has(token)) return json({ message: "Not Found" }, 404);
      this.revokedUserTokens.add(token);
      return new Response(null, { status: 204 });
    });

    net.on("GET", /^https:\/\/api\.github\.com\/user$/, (request) => {
      if (this.revokedUserTokens.has(bearer(request) ?? "")) return json({ message: "Bad credentials" }, 401);
      const userId = this.userTokens.get(bearer(request) ?? "");
      const user = userId === undefined ? undefined : this.users.get(userId);
      if (userId === undefined || !user) return json({ message: "Bad credentials" }, 401);
      return json({ id: userId, login: user.login });
    });

    net.on("GET", /^https:\/\/api\.github\.com\/user\/(\d+)$/, (request, url) => {
      if (!this.validInstallationToken(request)) return json({ message: "Bad credentials" }, 401);
      const id = Number(url.pathname.split("/").pop());
      const user = this.users.get(id);
      return user ? json({ id, login: user.login }) : json({ message: "Not Found" }, 404);
    });

    net.on("GET", /^https:\/\/api\.github\.com\/search\/issues\?/, async (request, url) => {
      if (!this.validInstallationToken(request)) return json({ message: "Bad credentials" }, 401);
      if (this.searchFailure !== null) return json({ message: "rate limited" }, this.searchFailure);
      const query = url.searchParams.get("q") ?? "";
      // Only PRs in this repo count, so a query missing either qualifier is refused.
      const terms = query.split(" ");
      if (!terms.includes("repo:Significant-Gravitas/AutoGPT") || !terms.includes("is:pr")) {
        return json({ message: "Validation Failed" }, 422);
      }
      const login = /author:(\S+)/.exec(query)?.[1] ?? "";
      const user = [...this.users.values()].find((candidate) => candidate.login === login);
      const count = user ? (query.includes("is:merged") ? user.merged : user.opened) : 0;
      const response = json({ total_count: count, incomplete_results: false, items: [] });
      const hook = this.afterSearch;
      this.afterSearch = null;
      if (hook) await hook();
      return response;
    });

    net.on("POST", new RegExp(`^https://api\\.github\\.com/app/installations/${INSTALLATION_ID}/access_tokens$`), async (request) => {
      const jwt = bearer(request) ?? "";
      const [header, payload, signature] = jwt.split(".");
      const { publicKey } = await appKeyPair();
      const valid = await crypto.subtle.verify(
        "RSASSA-PKCS1-v1_5",
        publicKey,
        base64UrlToBytes(signature ?? ""),
        new TextEncoder().encode(`${header}.${payload}`),
      );
      const claims = JSON.parse(new TextDecoder().decode(base64UrlToBytes(payload ?? ""))) as { iss?: string };
      if (!valid || claims.iss !== CLIENT_ID) return json({ message: "A JSON web token could not be decoded" }, 401);
      const token = `ghs-installation-${++this.serial}`;
      this.installationTokens.push(token);
      return json({ token, expires_at: new Date(this.clock.now + HOUR).toISOString() }, 201);
    });
  }
}

export interface World {
  env: Env;
  clock: Clock;
  net: FakeNet;
  discord: FakeDiscord;
  github: FakeGitHub;
  deps: Deps;
}

export async function makeWorld(overrides: Partial<Env> = {}): Promise<World> {
  const clock = new Clock();
  const net = new FakeNet();
  const discord = new FakeDiscord();
  discord.now = () => clock.now;
  const github = new FakeGitHub(clock);
  discord.install(net);
  github.install(net);
  return { env: await makeEnv(overrides), clock, net, discord, github, deps: { fetch: net.fetch, now: () => clock.now } };
}

function cookieFrom(response: Response): string {
  const header = response.headers.get("Set-Cookie") ?? "";
  return header.split(";")[0] ?? "";
}

export function get(world: World, path: string, cookie?: string): Promise<Response> {
  const headers = cookie ? { Cookie: cookie } : undefined;
  return handleRequest(new Request(`${ORIGIN}${path}`, { headers }), world.env, world.deps);
}

export interface WebLink {
  response: Response;
  html: string;
  discordScopes: string[];
}

// Drives the browser side of linking: the entry URL, Discord's redirect back,
// then GitHub's.
export async function linkThroughWeb(
  world: World,
  options: { entry: "link" | "linked_role"; discordUserId: string; githubUserId: number },
): Promise<WebLink> {
  const start = await get(world, options.entry === "link" ? "/link" : "/linked-role");
  const discordUrl = new URL(start.headers.get("Location") ?? "");
  const discordScopes = (discordUrl.searchParams.get("scope") ?? "").split(" ");
  const discordCode = world.discord.issueCode(options.discordUserId, discordScopes);
  const fromDiscord = await get(
    world,
    `/discord/callback?code=${discordCode}&state=${discordUrl.searchParams.get("state")}`,
    cookieFrom(start),
  );
  const githubUrl = new URL(fromDiscord.headers.get("Location") ?? "");
  const githubCode = world.github.issueCode(options.githubUserId, githubUrl.searchParams.get("code_challenge") ?? "");
  const response = await get(
    world,
    `/github/callback?code=${githubCode}&state=${githubUrl.searchParams.get("state")}`,
    cookieFrom(fromDiscord),
  );
  return { response, html: await response.clone().text(), discordScopes };
}

export async function unlinkThroughWeb(world: World, discordUserId: string): Promise<Response> {
  const start = await get(world, "/unlink");
  const discordUrl = new URL(start.headers.get("Location") ?? "");
  const scopes = (discordUrl.searchParams.get("scope") ?? "").split(" ");
  const code = world.discord.issueCode(discordUserId, scopes);
  return get(world, `/discord/callback?code=${code}&state=${discordUrl.searchParams.get("state")}`, cookieFrom(start));
}

export { cookieFrom };
