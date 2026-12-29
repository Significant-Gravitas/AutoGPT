import type { RedditApi } from "./reddit";

// Everything that reaches outside the app or reads the clock, so tests can
// replace it.
export interface Deps {
  fetch: (input: string, init?: RequestInit) => Promise<Response>;
  now: () => number;
  reddit: RedditApi;
}

// The installation a request runs in.
export interface Where {
  subredditName: string;
  subredditId: string;
}

export const MINUTE = 60_000;
export const HOUR = 60 * MINUTE;
export const DAY = 24 * HOUR;

export function log(event: string, fields: Record<string, unknown> = {}): void {
  console.log(JSON.stringify({ event, ...fields }));
}

export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
