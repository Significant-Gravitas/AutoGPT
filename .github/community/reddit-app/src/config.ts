import { REPOSITORY, REPOSITORY_RE } from "./github";

// The home subreddit: the one install that reads GitHub and writes release
// posts. Every other install crossposts its posts. Installs of older versions
// keep running, so this never changes.
export const HOME_SUBREDDIT = "AutoGPT";

// The developer settings every feature shares. Whoever is signed in to the
// CLI as the app's owner sets them with `npx devvit settings set`; moderators
// never see them. Older versions keep reading them, so their names and
// meanings never change.
export interface Shared {
  // The team's off switch for every subreddit. A text setting, "on", because
  // the CLI stores developer booleans as text, which always reads true.
  paused: boolean;
  // In the test subreddit the app acts as the home, reads the test repository
  // instead of AutoGPT's, and posts without the moderators' switch.
  testMode: boolean;
  home: boolean;
  repository: string;
  // A GitHub token with no permissions, for GitHub's higher rate limit. Empty
  // unless reads without one are refused.
  githubToken: string;
}

function text(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

export function sharedConfig(values: Record<string, unknown>, subredditName: string): Shared {
  const testSubreddit = text(values.testSubreddit).replace(/^\/?r\//i, "");
  const testRepository = text(values.testRepository);
  const here = subredditName.toLowerCase();
  const testMode = testSubreddit !== "" && testSubreddit.toLowerCase() === here && REPOSITORY_RE.test(testRepository);
  return {
    paused: text(values.paused).toLowerCase() === "on",
    testMode,
    home: testMode || here === HOME_SUBREDDIT.toLowerCase(),
    repository: testMode ? testRepository : REPOSITORY,
    githubToken: text(values.githubToken),
  };
}
