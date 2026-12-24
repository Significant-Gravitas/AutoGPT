import { applyTier, restoreAfterAbortedMove, stripTierRoles, type ApplyOutcome } from "./apply";
import { BADGE_METADATA_KEY } from "./badge";
import { randomToken, sha256Base64Url } from "./crypto";
import {
  currentUserId,
  exchangeCode,
  getMember,
  joinGuild,
  revokeToken,
  writeRoleConnection,
} from "./discord";
import { MINUTE, log, type Deps, type Env } from "./env";
import {
  authenticatedUser,
  countPrs,
  exchangeUserCode,
  installationToken,
  revokeUserToken,
  type GitHubUser,
} from "./github";
import {
  bannedPage,
  linkedPage,
  signInProblemPage,
  unlinkedPage,
  type LinkedView,
  type SignInProblem,
} from "./pages";
import { CLEAR_SESSION_COOKIE, readSession, SESSION_TTL_MS, sessionCookie, type Flow, type Session } from "./session";
import {
  deleteLink,
  getExtraRoles,
  getLinkByDiscord,
  getLinkByGitHub,
  getTiers,
  recordJoin,
  saveLink,
  type Entry,
  type JoinOutcome,
} from "./store";
import { pickTier } from "./tier";

// `/link` is for people arriving from GitHub and may add them to the server.
// `/linked-role` is the Linked Roles Verification URL, used from inside
// Discord, so it never asks to join servers. `/unlink` only needs to clear
// the badge.
const SCOPES: Record<Flow, string> = {
  link: "identify role_connections.write guilds.join",
  linked_role: "identify role_connections.write",
  unlink: "identify role_connections.write",
};

function redirect(location: string, cookie: string): Response {
  const headers = new Headers({ Location: location, "Cache-Control": "no-store", "Referrer-Policy": "no-referrer" });
  headers.append("Set-Cookie", cookie);
  return new Response(null, { status: 302, headers });
}

export async function startFlow(env: Env, deps: Deps, flow: Flow): Promise<Response> {
  const session: Session = { flow, state: randomToken(), expiresAt: deps.now() + SESSION_TTL_MS };
  const params = new URLSearchParams({
    client_id: env.DISCORD_APPLICATION_ID,
    response_type: "code",
    redirect_uri: `${env.PUBLIC_ORIGIN}/discord/callback`,
    scope: SCOPES[flow],
    state: session.state,
  });
  return redirect(`https://discord.com/oauth2/authorize?${params}`, await sessionCookie(env, session));
}

function signInProblem(session: Session | null, params: URLSearchParams, now: number): SignInProblem | null {
  if (session === null) return "missing";
  if (session.expiresAt < now) return "expired";
  const state = params.get("state");
  if (state === null || state !== session.state) return "mismatch";
  if (params.has("error")) return "cancelled";
  if (!params.get("code")) return "mismatch";
  return null;
}

export async function discordCallback(request: Request, env: Env, deps: Deps): Promise<Response> {
  const params = new URL(request.url).searchParams;
  const session = await readSession(request, env);
  const problem = signInProblem(session, params, deps.now());
  if (problem !== null || session === null) {
    if (session?.discord) await revokeToken(env, deps, session.discord.accessToken);
    return signInProblemPage(env, problem ?? "missing", session?.flow, CLEAR_SESSION_COOKIE);
  }

  const token = await exchangeCode(env, deps, params.get("code") ?? "", `${env.PUBLIC_ORIGIN}/discord/callback`);
  let handedToGitHub = false;
  try {
    const discordId = await currentUserId(deps, token.accessToken);
    if (session.flow === "unlink") return await unlink(env, deps, discordId, token.accessToken, token.scopes);

    const pkceVerifier = randomToken();
    const next: Session = {
      flow: session.flow,
      state: randomToken(),
      expiresAt: deps.now() + SESSION_TTL_MS,
      discord: { id: discordId, accessToken: token.accessToken, scopes: token.scopes },
      pkceVerifier,
    };
    const githubParams = new URLSearchParams({
      client_id: env.GITHUB_APP_CLIENT_ID,
      redirect_uri: `${env.PUBLIC_ORIGIN}/github/callback`,
      state: next.state,
      code_challenge: await sha256Base64Url(pkceVerifier),
      code_challenge_method: "S256",
    });
    const response = redirect(`https://github.com/login/oauth/authorize?${githubParams}`, await sessionCookie(env, next));
    handedToGitHub = true;
    return response;
  } finally {
    if (!handedToGitHub) await revokeToken(env, deps, token.accessToken);
  }
}

export async function githubCallback(request: Request, env: Env, deps: Deps): Promise<Response> {
  const params = new URL(request.url).searchParams;
  const session = await readSession(request, env);
  const discord = session?.discord;
  try {
    const problem = signInProblem(session, params, deps.now());
    if (problem !== null || session === null || discord === undefined || session.flow === "unlink") {
      return signInProblemPage(env, problem ?? "missing", session?.flow, CLEAR_SESSION_COOKIE);
    }
    const githubToken = await exchangeUserCode(
      env,
      deps,
      params.get("code") ?? "",
      session.pkceVerifier ?? "",
      `${env.PUBLIC_ORIGIN}/github/callback`,
    );
    let github: GitHubUser;
    try {
      github = await authenticatedUser(deps, githubToken);
    } finally {
      await revokeUserToken(env, deps, githubToken);
    }
    const result = await completeLink(
      env,
      deps,
      { entry: session.flow, discordId: discord.id, accessToken: discord.accessToken, scopes: discord.scopes },
      github,
    );
    return result === "banned" ? bannedPage(env, CLEAR_SESSION_COOKIE) : linkedPage(env, result, CLEAR_SESSION_COOKIE);
  } finally {
    if (discord !== undefined) await revokeToken(env, deps, discord.accessToken);
  }
}

export interface LinkInput {
  entry: Entry;
  discordId: string;
  accessToken: string;
  scopes: string[];
}

// Runs once both sign-ins are done: join, link, count, badge, role.
export async function completeLink(
  env: Env,
  deps: Deps,
  input: LinkInput,
  github: GitHubUser,
): Promise<LinkedView | "banned"> {
  const now = deps.now();

  // The join goes first, so a banned account never gets a link.
  let join: JoinOutcome = "not_attempted";
  if (input.entry === "link" && input.scopes.includes("guilds.join")) {
    join = await joinGuild(env, deps, input.discordId, input.accessToken);
  }
  await recordJoin(env, now, input.entry, join);
  if (join === "banned") return "banned";

  let counts: { opened: number; merged: number } | null = null;
  try {
    const token = await installationToken(env, deps, MINUTE);
    counts = await countPrs(deps, token, env.GITHUB_REPO, github.login);
  } catch (error) {
    log("link_count_failed", { error: String(error) });
  }

  // The link follows GitHub: another Discord account's link to this GitHub
  // account loses its tier roles, and the extra roles the bot gave it, right
  // before the link moves. If Discord won't take them off, the link stays
  // where it is, so no account is left holding them without a link, and that
  // account gets back what the move had already taken off.
  const tiers = await getTiers(env);
  const extras = await getExtraRoles(env);
  const previous = await getLinkByGitHub(env, github.id);
  if (previous !== null && previous.discord_id !== input.discordId) {
    const strip = await stripTierRoles(env, deps, previous, tiers, extras, true);
    if (!strip.done) {
      await restoreAfterAbortedMove(env, deps, previous, strip.removed, now);
      throw new Error("the previous account's tier roles couldn't be removed");
    }
  }

  // On a relink to a different GitHub account, the roles this member holds
  // now decide which extra-role records the new link keeps. The record is read
  // first, so `saveLink` can tell whether a grant landed after the roles.
  let heldRoles: string[] | null = null;
  const current = await getLinkByDiscord(env, input.discordId);
  if (current !== null && current.github_id !== github.id) {
    try {
      heldRoles = (await getMember(env, deps, input.discordId))?.roles ?? [];
    } catch (error) {
      log("relink_roles_unread", { error: String(error) });
    }
  }

  const row = await saveLink(env, {
    discordId: input.discordId,
    githubId: github.id,
    githubLogin: github.login,
    opened: counts?.opened ?? 0,
    merged: counts?.merged ?? 0,
    now,
    dirty: counts === null,
    heldRoles,
    expectedState: current?.extra_state ?? null,
  });

  let badgeWritten = false;
  if (input.scopes.includes("role_connections.write")) {
    try {
      await writeRoleConnection(env, deps, input.accessToken, {
        platform_name: "GitHub",
        platform_username: github.login,
        metadata: { [BADGE_METADATA_KEY]: "1" },
      });
      badgeWritten = true;
    } catch (error) {
      log("badge_write_failed", { error: String(error) });
    }
  }

  // Uncounted links are left dirty and due; the next cron run counts them and
  // sets the role.
  const added: string[] = [];
  const refused: string[] = [];
  const apply: ApplyOutcome | "deferred" =
    counts === null ? "deferred" : await applyTier(env, deps, row, tiers, extras, added, refused);
  const tier = counts === null ? null : pickTier(tiers, row.opened_prs, row.merged_prs);
  return {
    entry: input.entry,
    login: row.github_login,
    opened: row.opened_prs,
    merged: row.merged_prs,
    tierName: tier?.name ?? null,
    tierRefused: tier !== null && refused.includes(tier.role_id),
    extrasGiven: extras.filter((extra) => added.includes(extra.role_id)).map((extra) => extra.name),
    badgeWritten,
    apply,
    join,
  };
}

// Clears the badge even when there's no link, so an account that lost its
// link to a move can still remove the badge it kept.
async function unlink(env: Env, deps: Deps, discordId: string, accessToken: string, scopes: string[]) {
  let badgeCleared = false;
  if (scopes.includes("role_connections.write")) {
    try {
      await writeRoleConnection(env, deps, accessToken, {
        platform_name: "GitHub",
        metadata: { [BADGE_METADATA_KEY]: "0" },
      });
      badgeCleared = true;
    } catch (error) {
      log("badge_clear_failed", { error: String(error) });
    }
  }
  const row = await getLinkByDiscord(env, discordId);
  let rolesRemoved = true;
  if (row !== null) {
    rolesRemoved = (await stripTierRoles(env, deps, row, await getTiers(env), await getExtraRoles(env), false)).done;
    // The link goes even if a role couldn't be taken off: the member asked
    // for their data to be deleted, and the page tells them about the role.
    await deleteLink(env, discordId);
  }
  return unlinkedPage(env, row !== null, rolesRemoved, badgeCleared, CLEAR_SESSION_COOKIE);
}
