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

// By a moderator, which a sync undoes, or by Reddit, which the app never undoes.
export function removed(tag: string, permalink: string, byModerator: boolean): Note {
  return {
    subject: `The release post for ${name(tag)} was removed`,
    body: (byModerator
      ? [
          `[The post](${permalink}) for ${name(tag)} was removed by a moderator, so the app leaves it as it is.`,
          `To put it back, run ${SYNC} with the tag \`${tag}\`.`,
        ]
      : [
          `Reddit removed [the post](${permalink}) for ${name(tag)}, so the app leaves it as it is.`,
          "The app never puts back a post that Reddit removed.",
        ]
    ).join("\n\n"),
  };
}

// In held and byHand, `release` is its name, such as "AutoGPT Platform v0.12.5".
export function held(release: string, permalink: string): Note {
  return {
    subject: `The release post for ${release} is waiting for approval`,
    body: [
      `AutoModerator or Reddit's filters are holding [the post](${permalink}) for ${release}. The app never approves its own posts.`,
      "If you want it up, approve it in the mod queue. The app then takes it from there, and highlights it if highlighting is on.",
    ].join("\n\n"),
  };
}

export function byHand(release: string, permalink: string, problems: string[]): Note {
  return {
    subject: `Finish the release post for ${release} by hand`,
    body: [`[The post](${permalink}) for ${release} is up, but:`, problems.map((problem) => `- ${problem}`).join("\n")].join("\n\n"),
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

// A release posts by itself within a day of AutoGPT's Discord announcement
// pinging for it, and within two days of coming out; this one didn't go up in
// that time.
export function missed(tag: string, repository: string): Note {
  return {
    subject: `${name(tag)} wasn't posted`,
    body: [
      `AutoGPT's Discord announcement pinged for ${name(tag)}, but the app couldn't post it in time, so it won't post it by itself.`,
      `To post it, run ${SYNC} with the tag \`${tag}\`.`,
      notesLink(tag, repository),
    ].join("\n\n"),
  };
}

// GitHub's record of the Discord announcement doesn't say whether it pinged.
export function unconfirmed(tag: string, repository: string): Note {
  return {
    subject: `Check whether ${name(tag)} should be posted`,
    body: [
      `The app couldn't tell whether AutoGPT's Discord announcement pinged for ${name(tag)}, so it hasn't posted it by itself.`,
      `If the release should be on Reddit, run ${SYNC} with the tag \`${tag}\`.`,
      notesLink(tag, repository),
    ].join("\n\n"),
  };
}

// The notes below are sent once, not with every release.

export function flairMissing(text: string): Note {
  return {
    subject: `Release posts have no "${text}" flair`,
    body: [
      `There is no post flair called "${text}" here, so release posts go up without one. To give them one, create a moderator-only post flair with that text, or name another in the app's settings.`,
      "This note comes once. It comes again if the flair is deleted after it has been found.",
    ].join("\n\n"),
  };
}

export function highlightsFull(): Note {
  return {
    subject: "Release posts aren't highlighted: the highlights are full",
    body: [
      "The subreddit already has six community highlights, so the app didn't highlight the new release post: a seventh would push one of yours out.",
      'To have release posts highlighted, take one highlight off. To stop trying, set "Highlight each release post for this many days" to 0. This note comes once.',
    ].join("\n\n"),
  };
}

export function crosspostsRefused(): Note {
  return {
    subject: "Release posts can't be crossposted here",
    body: [
      "The app shares AutoGPT's release posts from r/AutoGPT as crossposts, and Reddit refused one here. A subreddit that doesn't allow crossposts gets none.",
      'To get them, allow crossposts in the subreddit\'s settings. To stop the app trying, turn off "Post releases automatically". This note comes once.',
    ].join("\n\n"),
  };
}
