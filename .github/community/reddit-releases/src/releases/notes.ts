import { versionOf } from "./render";

// Notes to the subreddit's modmail. Fixed text, the tag and links the app
// builds; nothing from the release notes.

export interface Note {
  subject: string;
  body: string;
}

const SYNC = "**Sync a release post** from the subreddit's moderator menu";

function name(tag: string): string {
  return `AutoGPT Platform ${versionOf(tag)}`;
}

function notesLink(tag: string, repository: string): string {
  return `Release notes: https://github.com/${repository}/releases/tag/${tag}`;
}

export function unknown(tag: string, repository: string): Note {
  return {
    subject: `Check the release post for ${name(tag)}`,
    body: [
      `The app couldn't tell whether it posted ${name(tag)}, so it has stopped for this release.`,
      `Look for the post in the subreddit, then run ${SYNC} with the tag \`${tag}\`. A sync takes over a post that is already there, and posts the release if there isn't one.`,
      notesLink(tag, repository),
    ].join("\n\n"),
  };
}

export function removed(tag: string, permalink: string): Note {
  return {
    subject: `The release post for ${name(tag)} was removed`,
    body: [
      `[The post](${permalink}) for ${name(tag)} was removed, by a moderator or by Reddit, so the app leaves it as it is.`,
      `To put it back, run ${SYNC} with the tag \`${tag}\`.`,
    ].join("\n\n"),
  };
}

export function byHand(tag: string, permalink: string, problems: string[]): Note {
  return {
    subject: `Finish the release post for ${name(tag)} by hand`,
    body: [`[The post](${permalink}) for ${name(tag)} is up, but:`, problems.map((problem) => `- ${problem}`).join("\n")].join(
      "\n\n",
    ),
  };
}

export function late(tag: string, repository: string): Note {
  return {
    subject: `${name(tag)} wasn't posted`,
    body: [
      `The notes for ${name(tag)} have highlights now, but it came out over 24 hours ago, so the app doesn't post it by itself.`,
      `To post it, run ${SYNC} with the tag \`${tag}\`.`,
      notesLink(tag, repository),
    ].join("\n\n"),
  };
}

export function outage(): Note {
  return {
    subject: "Release posts are paused: the app can't read GitHub",
    body: [
      "The app hasn't been able to read the releases from GitHub for 6 hours, so new releases aren't being posted.",
      "It keeps trying every 15 minutes and carries on by itself once GitHub answers. Nothing needs doing unless this goes on for days.",
    ].join("\n\n"),
  };
}
