import type { ApplyOutcome } from "./apply";
import type { Env } from "./env";
import type { Flow } from "./session";
import type { Entry, JoinOutcome } from "./store";

export const PRIVACY_LINE =
  "We store your Discord and GitHub account ids and your PR counts to keep your role current.";
const SOURCE_URL = "https://github.com/Significant-Gravitas/AutoGPT/tree/dev/.github/community/linked-roles";
const BADGE_STEPS =
  "Open the server, click the server name at the top left, choose Linked Roles, pick GitHub Linked and press Finish.";

// The fonts and the logo are files in public/, served from this origin.
const STYLE = `
@font-face { font-family: Geist; src: url(/fonts/geist-latin-400-normal.woff2) format("woff2"); font-weight: 400; font-display: swap; }
@font-face { font-family: Geist; src: url(/fonts/geist-latin-600-normal.woff2) format("woff2"); font-weight: 600; font-display: swap; }
@font-face { font-family: Poppins; src: url(/fonts/poppins-latin-600-normal.woff2) format("woff2"); font-weight: 600; font-display: swap; }
:root { color-scheme: dark; --text: #dbdee1; --strong: #f2f3f5; --muted: #a3a6ae; --link: #c9b3ff; --purple: #7733f5; }
html { background: #0a0a0e; }
body { margin: 0; color: var(--text); font: 16px/1.55 Geist, system-ui, -apple-system, "Segoe UI", sans-serif; background: radial-gradient(120% 34rem at 50% 0, rgba(119, 51, 245, 0.42), rgba(119, 51, 245, 0) 62%) no-repeat, #0a0a0e; }
.wrap { max-width: 36rem; margin: 0 auto; padding: 1.4rem 1.1rem 2.5rem; }
.top { display: flex; align-items: center; gap: 0.65rem; }
.top img { width: 36px; height: 36px; border-radius: 50%; background: #ffffff; }
.top b { display: block; color: var(--strong); font-weight: 600; line-height: 1.25; }
.top span { color: #949ba4; font-size: 0.82rem; }
main { margin-top: 1rem; padding: 1.25rem 1.15rem; border-radius: 14px; background: rgba(255, 255, 255, 0.045); border: 1px solid rgba(255, 255, 255, 0.08); }
h1 { font: 600 1.7rem/1.2 Poppins, Geist, system-ui, sans-serif; letter-spacing: -0.01em; color: #ffffff; margin: 0 0 0.9rem; }
h2 { font: 600 1rem/1.3 Geist, system-ui, sans-serif; color: var(--strong); margin: 1.4rem 0 0.6rem; }
p { margin: 0 0 0.85rem; }
strong { color: var(--strong); font-weight: 600; }
a { color: var(--link); }
ul { margin: 0 0 0.85rem; padding-left: 1.25rem; }
li { margin: 0.25rem 0; }
.button { display: block; margin-top: 1rem; padding: 0.7rem 1rem; border-radius: 6px; background: var(--purple); color: #ffffff; text-align: center; text-decoration: none; font-weight: 600; }
.guide { margin-top: 0.4rem; }
.mock { display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem; font-size: 0.8rem; }
.menu, .sheet { padding: 0.5rem; border-radius: 8px; background: rgba(0, 0, 0, 0.45); border: 1px solid rgba(255, 255, 255, 0.06); }
.srv { display: flex; justify-content: space-between; padding: 0.25rem 0.4rem 0.5rem; margin-bottom: 0.35rem; border-bottom: 1px solid #2b2d31; color: var(--strong); font-weight: 600; }
.item { padding: 0.3rem 0.4rem; border-radius: 4px; color: #b5bac1; }
.item.on { background: var(--purple); color: #ffffff; }
.sheet .t { padding: 0.25rem 0.25rem 0.5rem; color: var(--strong); font-weight: 600; }
.opt { display: flex; align-items: center; gap: 0.4rem; padding: 0.45rem 0.5rem; border-radius: 6px; background: rgba(255, 255, 255, 0.06); color: var(--strong); }
.opt i { width: 0.6rem; height: 0.6rem; border-radius: 50%; border: 2px solid #a476f8; }
.finish { margin-top: 0.6rem; padding: 0.35rem; border-radius: 4px; background: var(--purple); color: #ffffff; text-align: center; font-weight: 600; }
.caption { margin: 0.6rem 0 0; color: var(--muted); font-size: 0.9rem; }
.small { margin: 1rem 0.2rem 0; color: #8e929b; font-size: 0.82rem; line-height: 1.5; }
`;

const HTML_HEADERS: Record<string, string> = {
  "Content-Type": "text/html; charset=utf-8",
  "Cache-Control": "no-store",
  "Content-Security-Policy":
    "default-src 'none'; style-src 'unsafe-inline'; font-src 'self'; img-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
  // The callback URLs carry OAuth codes; nothing should leak them onward.
  "Referrer-Policy": "no-referrer",
  "X-Content-Type-Options": "nosniff",
};

export function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function host(env: Env): string {
  return new URL(env.PUBLIC_ORIGIN).host;
}

// `body` is trusted markup; every value from outside goes through escapeHtml.
function page(env: Env, title: string, body: string, status = 200, cookie?: string): Response {
  const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escapeHtml(title)} · AutoGPT Discord</title>
<link rel="icon" href="/logo.png">
<style>${STYLE}</style>
</head>
<body>
<div class="wrap">
<header class="top"><img src="/logo.png" alt="" width="36" height="36"><div><b>AutoGPT Roles</b><span>${escapeHtml(host(env))}</span></div></header>
<main>
<h1>${escapeHtml(title)}</h1>
${body}
</main>
<p class="small">${PRIVACY_LINE} Privacy and unlinking: <a href="/privacy">${escapeHtml(host(env))}/privacy</a></p>
</div>
</body>
</html>`;
  const headers = new Headers(HTML_HEADERS);
  if (cookie) headers.append("Set-Cookie", cookie);
  return new Response(html, { status, headers });
}

function paragraphs(...lines: string[]): string {
  return lines.map((line) => `<p>${line}</p>`).join("\n");
}

function inviteLink(env: Env): string {
  const url = escapeHtml(env.INVITE_URL);
  return `<a href="${url}">${url.replace(/^https:\/\//, "")}</a>`;
}

function startPath(flow: Flow | undefined): string {
  if (flow === "linked_role") return "/linked-role";
  if (flow === "unlink") return "/unlink";
  return "/link";
}

export function landingPage(env: Env): Response {
  return page(
    env,
    "AutoGPT contributor roles",
    paragraphs(
      "Link your GitHub account to your Discord account, and the AutoGPT Discord gives you a role for the pull requests you open and merge in Significant-Gravitas/AutoGPT. It updates by itself as your PRs merge.",
      `<a class="button" href="/link">Link GitHub and join the Discord</a>`,
      "Already in the server? Open the server menu, choose Linked Roles and pick GitHub Linked.",
    ),
  );
}

export interface LinkedView {
  entry: Entry;
  login: string;
  opened: number;
  merged: number;
  tierName: string | null;
  // True when Discord refused the tier role, as it does for a role ranked above the bot.
  tierRefused: boolean;
  // Extra roles, such as Contributor, that the bot gave while linking.
  extrasGiven: string[];
  // False when Discord didn't save the badge's connection.
  badgeWritten: boolean;
  // "deferred" when the PRs couldn't be counted during linking and the cron
  // will do it.
  apply: ApplyOutcome | "deferred";
  join: JoinOutcome;
}

function linkedLine(env: Env, view: LinkedView): string[] {
  const who = `<strong>${escapeHtml(view.login)}</strong>`;
  const retry = `Discord didn't save your GitHub Linked badge. <a href="${startPath(view.entry)}">Link again</a> to add it.`;
  if (view.entry === "linked_role") {
    return view.badgeWritten
      ? [`You're linked as ${who}. Go back to Discord and press Finish to get the GitHub Linked badge.`]
      : [`You're linked as ${who}. ${retry}`];
  }
  // With the badge saved, the steps to add it come last, as the guide.
  const tail = view.badgeWritten ? "" : ` ${retry}`;
  const after = view.badgeWritten ? [] : [retry];
  switch (view.join) {
    case "joined":
      return [`You're linked as ${who} and you've joined the AutoGPT Discord.${tail}`];
    case "already_member":
      return [`You're linked as ${who}.${tail}`];
    case "guild_limit":
      return [
        `You're linked as ${who}, but you've reached Discord's limit on how many servers you can join, so we couldn't add you to the AutoGPT server. Leave one, then join with ${inviteLink(env)}.`,
        ...after,
      ];
    default:
      return [`You're linked as ${who}, but we couldn't add you to the AutoGPT server. Join with ${inviteLink(env)}.`, ...after];
  }
}

// Discord's server menu and Linked Roles sheet, drawn in HTML; the caption says the same in words.
function badgeGuide(env: Env, join: JoinOutcome): string {
  const button =
    join === "joined" || join === "already_member"
      ? `<a class="button" href="https://discord.com/channels/${escapeHtml(env.DISCORD_GUILD_ID)}">Open the AutoGPT server</a>`
      : `<a class="button" href="${escapeHtml(env.INVITE_URL)}">Join the AutoGPT server</a>`;
  return `<section class="guide">
<h2>Add the GitHub Linked badge</h2>
<div class="mock" aria-hidden="true">
<div class="menu"><div class="srv"><span>AutoGPT</span><span>&#8964;</span></div><div class="item">Server Boost</div><div class="item">Invite People</div><div class="item on">Linked Roles</div><div class="item">Notification Settings</div></div>
<div class="sheet"><div class="t">Linked Roles</div><div class="opt"><i></i>GitHub Linked</div><div class="finish">Finish</div></div>
</div>
<p class="caption">${BADGE_STEPS}</p>
${button}
</section>`;
}

function tierLine(env: Env, view: LinkedView): string {
  if (view.apply === "deferred") {
    return "We couldn't count your pull requests just now. We'll try again within five minutes, and give you a role if you've opened a pull request.";
  }
  if (view.tierName === null) return "Your first tier role arrives when you open a pull request.";
  const tier = `<strong>${escapeHtml(view.tierName)}</strong>`;
  const later = "If you wait more than an hour, it can take up to a day.";
  switch (view.apply) {
    case "applied":
      return view.tierRefused
        ? `Discord didn't let us give you the ${tier} role just now. We'll try again within a day.`
        : `Your ${tier} role is already on your account and will update by itself as your PRs merge.`;
    case "screening":
      return `Your ${tier} role arrives within about ten minutes of accepting the server rules in Discord. ${later}`;
    case "not_member":
      return view.entry === "linked_role"
        ? `Your ${tier} role arrives within about ten minutes of joining the server with ${inviteLink(env)}. ${later}`
        : `Your ${tier} role arrives within about ten minutes of joining the server. ${later}`;
    default:
      return `Your ${tier} role arrives within about ten minutes.`;
  }
}

export function linkedPage(env: Env, view: LinkedView, cookie: string): Response {
  const counts =
    view.apply === "deferred"
      ? []
      : [`Pull requests in Significant-Gravitas/AutoGPT: ${view.opened} opened, ${view.merged} merged.`];
  const extras = view.extrasGiven.map(
    (name) => `Your <strong>${escapeHtml(name)}</strong> role is on your account. It stays as you move up.`,
  );
  const guide = view.entry !== "linked_role" && view.badgeWritten ? `\n${badgeGuide(env, view.join)}` : "";
  return page(
    env,
    "You're linked",
    paragraphs(...linkedLine(env, view), ...counts, ...extras, tierLine(env, view)) + guide,
    200,
    cookie,
  );
}

export function unlinkedPage(
  env: Env,
  hadLink: boolean,
  rolesRemoved: boolean,
  badgeCleared: boolean,
  cookie: string,
): Response {
  const retry = `Discord didn't clear the GitHub Linked badge. <a href="/unlink">Unlink again</a> to clear it.`;
  const badge = badgeCleared ? "The GitHub Linked badge leaves your profile within a minute." : retry;
  return hadLink
    ? page(
        env,
        "Unlinked",
        paragraphs(
          rolesRemoved
            ? `We removed your contributor roles and deleted your link. ${badge}`
            : `We deleted your link, but Discord wouldn't let us take your contributor role off. A moderator can remove it. ${badge}`,
        ),
        200,
        cookie,
      )
    : page(
        env,
        "Nothing to unlink",
        paragraphs(
          badgeCleared
            ? "This Discord account wasn't linked. If a GitHub Linked badge was still showing, it's cleared now."
            : `This Discord account wasn't linked. ${retry}`,
        ),
        200,
        cookie,
      );
}

export type SignInProblem = "missing" | "expired" | "mismatch" | "cancelled";

export function signInProblemPage(env: Env, problem: SignInProblem, flow: Flow | undefined, cookie: string): Response {
  const again = `<a href="${startPath(flow)}">Start again</a>.`;
  switch (problem) {
    case "missing":
      return page(
        env,
        "Sign-in not found",
        paragraphs(`This sign-in didn't start here, or your browser didn't keep its cookie. ${again}`),
        400,
        cookie,
      );
    case "expired":
      return page(env, "Sign-in expired", paragraphs(`A sign-in has ten minutes to finish. ${again}`), 400, cookie);
    case "mismatch":
      return page(env, "Sign-in didn't match", paragraphs(`Nothing was linked. ${again}`), 400, cookie);
    case "cancelled":
      return page(env, "Nothing was linked", paragraphs(`You cancelled the sign-in, so nothing was linked. ${again}`), 200, cookie);
  }
}

export function bannedPage(env: Env, cookie: string): Response {
  return page(env, "Can't join", paragraphs("This Discord account can't join the AutoGPT server."), 403, cookie);
}

export function errorPage(env: Env, cookie?: string): Response {
  return page(
    env,
    "Something went wrong",
    paragraphs("Something went wrong on our side. Try again in a few minutes."),
    500,
    cookie,
  );
}

export function notFoundPage(env: Env): Response {
  return page(env, "Not found", paragraphs(`There's nothing here. <a href="/">Start at the beginning</a>.`), 404);
}

export function privacyPage(env: Env): Response {
  return page(
    env,
    "Privacy",
    `${paragraphs(
      `${escapeHtml(host(env))} links your Discord account to your GitHub account so the AutoGPT Discord can give you a role for the pull requests you open and merge in Significant-Gravitas/AutoGPT.`,
    )}
<p>What we store:</p>
<ul>
<li>your Discord user id;</li>
<li>your GitHub user id and username;</li>
<li>how many pull requests you've opened and merged;</li>
<li>the roles we gave you, or saw you already had, and when;</li>
<li>if we find you aren't in the server, or haven't accepted its rules, when we first saw that, kept until we next set your roles or you sign in again;</li>
<li>when you linked and when we last checked your pull requests.</li>
</ul>
${paragraphs(
  "What we don't store: Discord or GitHub tokens, email addresses, IP addresses or messages. Your Discord sign-in is used while you link. When you finish or cancel, we ask Discord to revoke it. If that fails, or you leave partway, it stays valid until Discord expires it, within a week.",
  "We count how many people join through the link, without recording who.",
  "When your fifth pull request merges, a comment on it may say that you have linked. It never says which Discord account.",
  "Discord shows a GitHub Linked connection with your GitHub username on your profile. It shows the username you had when you linked; link again to update it. Unlinking clears it.",
  "If another Discord account links the same GitHub account, the link moves there and the old account loses its contributor roles. The old account keeps the GitHub Linked connection on its profile until it signs in to unlink.",
  `To unlink, go to <a href="/unlink">${escapeHtml(host(env))}/unlink</a> and sign in with Discord. We take off your contributor roles and delete your link.`,
  `The code is open source: <a href="${SOURCE_URL}">.github/community/linked-roles</a>.`,
)}`,
  );
}
