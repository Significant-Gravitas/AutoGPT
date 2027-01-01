import { isLongTeamName, teamInSentence } from "@/app/(platform)/teams/helpers";

import type { SignInScopes } from "@/app/api/__generated__/models/signInScopes";
import {
  NAMES,
  namePartsOf,
} from "@/components/contextual/SharedConnections/google-parts";

import type { ConnectOwner } from "./ConnectOwner";

// Everybody's own, so an address made for a team can't be there.
const PUBLIC_MAIL = new Set([
  "gmail.com",
  "googlemail.com",
  "outlook.com",
  "hotmail.com",
  "live.com",
  "yahoo.com",
  "icloud.com",
  "me.com",
  "proton.me",
  "protonmail.com",
  "aol.com",
  "gmx.de",
  "gmx.net",
]);

/** "finance@acme.com", at the person's own company. */
export function addressLike(name: string, email: string | undefined) {
  const domain = email?.split("@")[1]?.toLowerCase();
  const account = name
    .normalize("NFKD")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "");
  return domain && account && !PUBLIC_MAIL.has(domain)
    ? `${account}@${domain}`
    : null;
}

/** What it means that others will use it. Null for the person's own. */
export function whatItMeans(
  owner: ConnectOwner,
  isSignIn: boolean,
  email: string | undefined,
) {
  if (owner.kind === "you") return null;
  const isTeam = owner.kind === "team";
  const name = isTeam ? teamInSentence(owner.name, "the team") : owner.name;
  const everyone = `Everyone ${isTeam ? "in" : "at"} ${name}`;
  const forGood = `It is ${name}'s from then on, and you can't take it back.`;
  if (!isSignIn)
    return `${everyone} can use this key, and ${isTeam ? "the experts you choose" : "any team's expert that is given it"}. ${forGood}`;
  const address =
    isTeam && !isLongTeamName(owner.name)
      ? addressLike(owner.name, email)
      : null;
  return [
    `${everyone} will act as the account you sign in with.`,
    forGood,
    `Use one made for ${isTeam ? "the team" : name} if you have it${address ? `, like ${address}` : ""}.`,
  ].join(" ");
}

/** What the service is going to ask for, said before its window opens. Null
 *  where its page asks for no more than who signs in. */
export function whatItAsks(ask: SignInScopes | null, owner: ConnectOwner) {
  if (!ask) return null;
  const { provider, scopes, work_there: work } = ask;
  const noChoice = "It offers no smaller choice.";
  switch (provider) {
    case "google": {
      const parts = namePartsOf(scopes);
      const name =
        owner.kind === "team"
          ? teamInSentence(owner.name, "the team")
          : owner.name;
      const why =
        work === "needs_these" ? `, which ${name}'s workflows need` : "";
      return parts
        ? `Google will ask you to allow ${parts}${why}. You choose there.`
        : null;
    }
    case "github":
      return scopes.includes("repo")
        ? `GitHub will ask for all of that account's repositories, to read and change. ${noChoice}`
        : null;
    case "linear": {
      const made = pick(scopes, {
        "issues:create": "issues",
        "comments:create": "comments",
      });
      if (!scopes.includes("read"))
        return made
          ? `Linear will ask to create ${made} with that account. ${noChoice}`
          : null;
      return `Linear will ask to read everything that account can open${made ? `, and to create ${made} there` : ""}. ${noChoice}`;
    }
    case "reddit": {
      const managed = pick(scopes, {
        modposts: "posts",
        modcontributors: "members",
        modmail: "moderator mail",
      });
      return managed
        ? `Reddit will ask to manage the communities that account moderates: their ${managed}. ${noChoice}`
        : null;
    }
    default:
      return null;
  }
}

function pick(scopes: string[], words: Record<string, string>) {
  return NAMES.format(
    Object.keys(words)
      .filter((scope) => scopes.includes(scope))
      .map((scope) => words[scope]),
  );
}

interface Org {
  name: string;
  memberCount: number | null;
}

/** Who can use what is connected for the whole organization. */
export function whoInOrgCanUseIt({ name, memberCount }: Org) {
  const experts = "any team's expert that is given it";
  return memberCount !== null && memberCount > 1
    ? `All ${memberCount} members of ${name}, and ${experts}.`
    : `Everyone at ${name}, and ${experts}.`;
}
