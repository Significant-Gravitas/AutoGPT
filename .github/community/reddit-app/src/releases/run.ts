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

// Held by AutoModerator or Reddit's filters, or removed with no category
// given. A moderator approves such a post, never the app.
export function heldByFilter(post: PostState): boolean {
  return post.removedBy === undefined || post.removedBy === "automod_filtered" || post.removedBy === "reddit";
}

export interface PutBack {
  // up: the post is up, whether put back now or already. held: Reddit's
  // filters hold it, for a moderator to approve. removed: Reddit removed it,
  // or a moderator did and no sync asked for it back.
  result: "up" | "held" | "removed";
  // The app approved it now.
  restored: boolean;
  post: PostState;
}

// Puts one of the app's posts back up where the app may, and never one
// Reddit's filters held (`held`, or held now) or Reddit removed. Devvit's rules
// forbid an app to get round Reddit's enforcement, including any against the
// app itself. By itself the app undoes only its own removal; a moderator's
// sync (`bySync`) also undoes another moderator's.
export async function putBack(run: Run, postId: string, held: boolean, bySync: boolean): Promise<PutBack> {
  const { reddit } = run.deps;
  const post = await reddit.readPost(postId);
  if (!post.removed) return { result: "up", restored: false, post };
  if (held || heldByFilter(post)) return { result: "held", restored: false, post };
  // Reddit calls the app's own removal "author", since the app wrote the post.
  const mayUndo = post.removedBy === "author" || (bySync && post.removedBy === "moderator");
  if (!mayUndo) return { result: "removed", restored: false, post };
  await reddit.approve(postId);
  return { result: "up", restored: true, post };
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
// didn't make. `dropped` says the earlier ones are off. Only the newest
// release's post is highlighted, so a sync of an older release never takes
// the highlight: `newest` says whether this is it.
export async function highlightPost(
  run: Run,
  postId: string,
  earlier: string[],
  newest: boolean,
): Promise<{ highlighted: boolean; dropped: boolean; problems: string[] }> {
  const days = run.config.highlightDays;
  if (days <= 0) return { highlighted: false, dropped: false, problems: [] };
  if (!newest) {
    log("highlight_skipped", { post: postId, reason: "a newer release has a post" });
    return { highlighted: false, dropped: false, problems: [] };
  }
  const { reddit } = run.deps;
  let dropped = false;
  try {
    const current = await reddit.highlightedPostIds();
    const ours = earlier.filter((id) => current.includes(id));
    for (const id of ours) await reddit.unhighlight(id);
    dropped = true;
    // A moderator may add one while the app takes its own off, so the count
    // is read again. Devvit has no add-if-there's-room, so a moment's gap
    // between the count and the add remains.
    const live = ours.length ? await reddit.highlightedPostIds() : current;
    if (live.length >= MAX_HIGHLIGHTS) {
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
