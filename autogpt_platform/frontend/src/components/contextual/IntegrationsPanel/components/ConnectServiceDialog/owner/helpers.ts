import { isLongTeamName, teamInSentence } from "@/app/(platform)/teams/helpers";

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
