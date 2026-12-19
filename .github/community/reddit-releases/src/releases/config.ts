import { settings } from "@devvit/web/server";
import { REPOSITORY_RE } from "../github";
import { REPOSITORY } from "./render";

// The moderators' settings for release posts, by their devvit.json keys, with
// their defaults. devvit.json gives the same values; a test checks that they
// match.
export const DEFAULTS = {
  releasesAutoPost: false,
  releasesHighlightDays: 14,
  releasesFlair: "Release",
  releasesFooter:
    "Try it on [agpt.co](https://agpt.co/?utm_source=reddit&utm_medium=social&utm_campaign=shipped&utm_content=r-{subreddit}), or self-host from [GitHub](https://github.com/Significant-Gravitas/AutoGPT).",
};

export interface Config {
  autoPost: boolean;
  highlightDays: number;
  postFlair: string;
  // As posted: {subreddit} is already this subreddit's name, in lowercase.
  footer: string;
  repository: string;
  // In the developer's test subreddit the app reads the scratch repository and
  // posts without the moderators' switch.
  testMode: boolean;
}

function text(value: unknown, fallback: string): string {
  return typeof value === "string" ? value : fallback;
}

export async function readConfig(subredditName: string): Promise<Config> {
  const values = await settings.getAll<Record<string, unknown>>();
  const testSubreddit = text(values.testSubreddit, "").trim().replace(/^\/?r\//i, "");
  const testRepository = text(values.releasesTestRepository, "").trim();
  const testMode =
    testSubreddit !== "" &&
    testSubreddit.toLowerCase() === subredditName.toLowerCase() &&
    REPOSITORY_RE.test(testRepository);
  const days = typeof values.releasesHighlightDays === "number" ? values.releasesHighlightDays : DEFAULTS.releasesHighlightDays;
  return {
    autoPost: testMode || values.releasesAutoPost === true,
    highlightDays: Number.isFinite(days) ? Math.max(0, Math.floor(days)) : DEFAULTS.releasesHighlightDays,
    postFlair: text(values.releasesFlair, DEFAULTS.releasesFlair).trim(),
    footer: text(values.releasesFooter, DEFAULTS.releasesFooter).replaceAll("{subreddit}", subredditName.toLowerCase()),
    repository: testMode ? testRepository : REPOSITORY,
    testMode,
  };
}
