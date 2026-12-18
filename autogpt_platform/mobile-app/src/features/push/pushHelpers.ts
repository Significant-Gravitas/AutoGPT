import { homeLinkTarget } from "../home/helpers";

/** The `data` every push from the backend carries. */
export interface PushData {
  kind: "reply" | "approval";
  href: string;
  /** The user id the push was sent for. */
  account: string;
}

export type PushTarget =
  | { kind: "chat"; sessionID: string }
  | { kind: "team" }
  | { kind: "web"; url: string }
  | { kind: "home" };

export function parsePushData(data: unknown): PushData | null {
  if (!data || typeof data !== "object") return null;
  const { kind, href, account } = data as Record<string, unknown>;
  if (kind !== "reply" && kind !== "approval") return null;
  if (typeof href !== "string" || typeof account !== "string") return null;
  return { kind, href, account };
}

/** Where a tapped push goes; Home unless it belongs to whoever is signed in. */
export function pushTarget(data: unknown, currentAccount: string | null): PushTarget {
  const push = parsePushData(data);
  if (!push || !currentAccount || push.account !== currentAccount) {
    return { kind: "home" };
  }
  return homeLinkTarget(push.href) ?? { kind: "home" };
}

/** Hidden when it is another account's, or about the chat already on screen. */
export function showsInForeground(
  data: unknown,
  pathname: string,
  currentAccount: string | null,
) {
  const push = parsePushData(data);
  if (!push || !currentAccount || push.account !== currentAccount) return false;
  const target = homeLinkTarget(push.href);
  return !(target?.kind === "chat" && pathname === `/chat/${target.sessionID}`);
}
