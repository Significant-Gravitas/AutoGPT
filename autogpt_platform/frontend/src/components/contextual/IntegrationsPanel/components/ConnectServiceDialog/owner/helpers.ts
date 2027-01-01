import { teamInSentence } from "@/app/(platform)/teams/helpers";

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
  if (!isSignIn) return "Nobody can read the key once it is saved.";
  const isTeam = owner.kind === "team";
  const name = isTeam ? teamInSentence(owner.name, "the team") : owner.name;
  const address = isTeam ? addressLike(owner.name, email) : null;
  return [
    `Everyone ${isTeam ? "in" : "at"} ${name} will act as the account you sign in with.`,
    `It is ${name}'s from then on, and you can't take it back.`,
    `Use one made for ${isTeam ? "the team" : name} if you have it${address ? `, like ${address}` : ""}.`,
  ].join(" ");
}
