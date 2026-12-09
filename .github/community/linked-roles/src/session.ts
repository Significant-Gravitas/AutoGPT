import { seal, unseal } from "./crypto";
import { MINUTE, type Env } from "./env";

export type Flow = "link" | "linked_role" | "unlink";

// Everything the Worker needs between the Discord and GitHub sign-ins. It
// lives only in an encrypted, HttpOnly cookie that expires after ten minutes.
// The member's Discord access token is held here, never in D1. When a callback
// ends the flow, the Worker asks Discord to revoke it. If that fails, or the
// flow is left partway, it stays valid until Discord expires it.
export interface Session {
  flow: Flow;
  state: string;
  expiresAt: number;
  discord?: {
    id: string;
    accessToken: string;
    scopes: string[];
  };
  pkceVerifier?: string;
}

const COOKIE_NAME = "__Host-roles-session";
const PURPOSE = "session-v1";
export const SESSION_TTL_MS = 10 * MINUTE;

export async function sessionCookie(env: Env, session: Session): Promise<string> {
  const value = await seal(env.COOKIE_KEY, PURPOSE, JSON.stringify(session));
  return `${COOKIE_NAME}=${value}; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=${SESSION_TTL_MS / 1000}`;
}

export const CLEAR_SESSION_COOKIE = `${COOKIE_NAME}=; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=0`;

function cookieValue(request: Request, name: string): string | null {
  const header = request.headers.get("Cookie");
  if (!header) return null;
  for (const part of header.split(";")) {
    const separator = part.indexOf("=");
    if (separator > 0 && part.slice(0, separator).trim() === name) return part.slice(separator + 1).trim();
  }
  return null;
}

function isSession(value: unknown): value is Session {
  if (typeof value !== "object" || value === null) return false;
  const session = value as Partial<Session>;
  return (
    (session.flow === "link" || session.flow === "linked_role" || session.flow === "unlink") &&
    typeof session.state === "string" &&
    typeof session.expiresAt === "number"
  );
}

// Returns the session even after it expires, so a Discord token it holds can
// still be revoked. Callers check `expiresAt`.
export async function readSession(request: Request, env: Env): Promise<Session | null> {
  const value = cookieValue(request, COOKIE_NAME);
  if (!value) return null;
  const json = await unseal(env.COOKIE_KEY, PURPOSE, value);
  if (json === null) return null;
  try {
    const parsed: unknown = JSON.parse(json);
    return isSession(parsed) ? parsed : null;
  } catch {
    return null;
  }
}
