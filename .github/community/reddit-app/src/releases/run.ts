import { DAY, HOUR, errorText, log, type Deps, type Where } from "../env";
import { releaseLock, takeLock } from "../lock";
import type { PostState } from "../reddit";
import type { Config } from "./config";
import * as notes from "./notes";
import { versionOf } from "./render";
import { LOCK, botFlairSet, markBotFlairSet, noted, setNoted } from "./store";

// What the home install and the crossposting installs share.

// An automatic run posts or crossposts only a release post this recent.
export const FRESH_WINDOW = 24 * HOUR;
// A post is checked on each run for this long after it goes up.
export const WATCH_WINDOW = 14 * DAY;
// The user flair the app's account wears, where the subreddit has one.
export const BOT_FLAIR = "Bot";
// A subreddit holds six community highlights; a seventh pushes one out.
export const MAX_HIGHLIGHTS = 6;

export const BUSY = "Another check is running. Try again in a minute.";
// The team's pause stops everything that posts or edits. Remove still works.
export const PAUSED = "The AutoGPT team has paused this app, so it posts nothing for now. Remove a release post still works.";

export interface Run {
  deps: Deps;
  where: Where;
  config: Config;
  // What the run did, for the menu item's reply.
  done: string[];
  username?: string;
}

export function name(tag: string): string {
  return `AutoGPT Platform ${versionOf(tag)}`;
}

export function permalinkOf(subredditName: string, postId: string): string {
  return `https://www.reddit.com/r/${subredditName}/comments/${postId.replace(/^t3_/, "")}/`;
}

export async function withLock<T>(deps: Deps, where: Where, config: Config, busy: T, work: (run: Run) => Promise<T>): Promise<T> {
  const token = await takeLock(LOCK);
  if (!token) {
    log("busy");
    return busy;
  }
  try {
    return await work({ deps, where, config, done: [] });
  } finally {
    await releaseLock(LOCK, token);
  }
}

export async function appUsername(run: Run): Promise<string> {
  run.username ??= await run.deps.reddit.appUsername();
  return run.username;
}

// A note modmail hears once for `cause`, and again only when `value` changes
// or the cause clears.
export async function noteOnce(run: Run, cause: string, value: string, message: notes.Note): Promise<void> {
  if ((await noted(cause)) === value) return;
  try {
    await run.deps.reddit.sendModNote(run.where.subredditId, message.subject, message.body);
    await setNoted(cause, value);
    log("noted", { cause });
  } catch (error) {
    log("note_failed", { cause, error: errorText(error) });
  }
}

export async function clearNote(cause: string): Promise<void> {
  await setNoted(cause, null);
}

export function heldByFilter(post: PostState): boolean {
  return post.removedBy === undefined || post.removedBy === "automod_filtered" || post.removedBy === "reddit";
}

// The post flair to use, or a problem to report by hand. A missing flair is
// told to modmail once: a subreddit may choose to go without it.
export async function postFlair(run: Run): Promise<{ id?: string; problem?: string }> {
  const text = run.config.postFlair;
  if (!text) return {};
  try {
    const id = await run.deps.reddit.postFlairId(run.where.subredditName, text);
    if (id) {
      await clearNote("flair-missing");
      return { id };
    }
    log("flair_missing");
    await noteOnce(run, "flair-missing", text, notes.flairMissing(text));
    return {};
  } catch (error) {
    log("flair_failed", { error: errorText(error) });
    return { problem: `The app couldn't read the post flairs, so the post has no "${text}" flair. Set it by hand.` };
  }
}

// The Bot user flair, where the subreddit has one. A subreddit without one
// isn't told about it: not every subreddit flairs its bots.
export async function wearBotFlair(run: Run): Promise<string[]> {
  if (await botFlairSet()) return [];
  const { reddit } = run.deps;
  try {
    const id = await reddit.userFlairId(run.where.subredditName, BOT_FLAIR);
    if (!id) {
      log("bot_flair_missing");
      return [];
    }
    await reddit.setUserFlair(run.where.subredditName, await appUsername(run), id);
    await markBotFlairSet();
    return [];
  } catch (error) {
    log("user_flair_failed", { error: errorText(error) });
    return [`Giving the app's account the "${BOT_FLAIR}" user flair failed. Give it by hand.`];
  }
}

// Highlights a new post for the moderators' number of days, after taking off
// the app's own earlier highlights. It counts first and never adds a seventh,
// which would push out one of the moderators'. It never touches a highlight it
// didn't make. `dropped` says the earlier ones are off.
export async function highlightPost(
  run: Run,
  postId: string,
  earlier: string[],
): Promise<{ highlighted: boolean; dropped: boolean; problems: string[] }> {
  const days = run.config.highlightDays;
  if (days <= 0) return { highlighted: false, dropped: false, problems: [] };
  const { reddit } = run.deps;
  let dropped = false;
  try {
    let current = await reddit.highlightedPostIds();
    for (const id of earlier) {
      if (current.includes(id)) await reddit.unhighlight(id);
      current = current.filter((other) => other !== id);
    }
    dropped = true;
    if (current.length >= MAX_HIGHLIGHTS) {
      log("highlights_full", { post: postId });
      await noteOnce(run, "highlights-full", "full", notes.highlightsFull());
      return { highlighted: false, dropped, problems: [] };
    }
    await reddit.highlight(postId, new Date(run.deps.now() + days * DAY));
    await clearNote("highlights-full");
    return { highlighted: true, dropped, problems: [] };
  } catch (error) {
    log("highlight_failed", { post: postId, error: errorText(error) });
    return {
      highlighted: false,
      dropped,
      problems: ["Highlighting the post failed. Add it to the community highlights by hand, if you want it there."],
    };
  }
}
