export interface Env {
  DB: D1Database;

  PUBLIC_ORIGIN: string;
  DISCORD_APPLICATION_ID: string;
  DISCORD_GUILD_ID: string;
  BADGE_ROLE_ID: string;
  GITHUB_APP_CLIENT_ID: string;
  GITHUB_APP_INSTALLATION_ID: string;
  GITHUB_REPO: string;
  INVITE_URL: string;
  SYNC_BATCH_SIZE: string;

  DISCORD_CLIENT_SECRET: string;
  DISCORD_BOT_TOKEN: string;
  GITHUB_CLIENT_SECRET: string;
  GITHUB_APP_PRIVATE_KEY: string;
  GITHUB_WEBHOOK_SECRET: string;
  COOKIE_KEY: string;
  TOKEN_ENC_KEY: string;
  STATS_TOKEN: string;
  LINK_STATE_TOKEN: string;
}

// Everything that reaches outside the Worker or reads the clock, so tests can
// replace it.
export interface Deps {
  fetch: (input: string, init?: RequestInit) => Promise<Response>;
  now: () => number;
}

export const MINUTE = 60_000;
export const HOUR = 60 * MINUTE;
export const DAY = 24 * HOUR;

export function log(event: string, fields: Record<string, unknown> = {}): void {
  console.log(JSON.stringify({ event, ...fields }));
}
