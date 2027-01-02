import { settings } from "@devvit/web/server";
import { sharedConfig, type Shared } from "../config";

// The two values of "Which releases post by themselves".
export const PINGED_RELEASES = "pinged";
export const EVERY_RELEASE = "every";

// The moderators' settings for release posts, by their devvit.json keys, with
// their defaults. devvit.json gives the same values; a test checks that they
// match.
export const DEFAULTS = {
  releasesAutoPost: false,
  releasesHighlightDays: 0,
  releasesFlair: "Release",
  releasesFooter:
    "Try it on [agpt.co](https://agpt.co/?utm_source=reddit&utm_medium=social&utm_campaign=shipped&utm_content=r-{subreddit}), or self-host from [GitHub](https://github.com/Significant-Gravitas/AutoGPT).",
  releasesByThemselves: PINGED_RELEASES,
};

export interface Config extends Shared {
  autoPost: boolean;
  highlightDays: number;
  postFlair: string;
  // As posted: {subreddit} is already this subreddit's name, in lowercase.
  // Only the home subreddit writes posts, so only its footer is used.
  footer: string;
  // A release posts by itself only when AutoGPT's Discord announcement pinged
  // for it. False only for the exact value for every release with highlights.
  followPings: boolean;
}

function text(value: unknown, fallback: string): string {
  return typeof value === "string" ? value : fallback;
}

// Devvit gives a select setting's value as a list of one; the value alone is
// taken too. No value, any other value and any other form mean the releases
// Discord pinged for.
function everyRelease(value: unknown): boolean {
  if (Array.isArray(value)) return value.length === 1 && value[0] === EVERY_RELEASE;
  return value === EVERY_RELEASE;
}

export async function readConfig(subredditName: string): Promise<Config> {
  const values = await settings.getAll<Record<string, unknown>>();
  const shared = sharedConfig(values, subredditName);
  const days = typeof values.releasesHighlightDays === "number" ? values.releasesHighlightDays : DEFAULTS.releasesHighlightDays;
  return {
    ...shared,
    autoPost: shared.testMode || values.releasesAutoPost === true,
    highlightDays: Number.isFinite(days) ? Math.max(0, Math.floor(days)) : DEFAULTS.releasesHighlightDays,
    postFlair: text(values.releasesFlair, DEFAULTS.releasesFlair).trim(),
    footer: text(values.releasesFooter, DEFAULTS.releasesFooter).replaceAll("{subreddit}", subredditName.toLowerCase()),
    followPings: !everyRelease(values.releasesByThemselves),
  };
}
