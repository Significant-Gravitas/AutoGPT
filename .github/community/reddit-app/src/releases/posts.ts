import { log, type Deps, type Where } from "../env";
import type { Config } from "./config";
import { checkCrossposts, removeCrosspost, syncCrosspost } from "./crossposts";
import { checkHome, removeHome, syncHome } from "./home";
import { isPlatformTag } from "./render";
import { BUSY, PAUSED, withLock } from "./run";
import { forgetReads } from "./store";

// What the schedule and the moderators' menu items run. The home subreddit
// reads GitHub and writes the posts; every other subreddit crossposts them.

const NOT_A_TAG = "That isn't a platform release tag, such as autogpt-platform-beta-v0.12.5.";
const POSTING_OFF = "Posting releases automatically is off in the app's settings.";

// The job the schedule runs every 15 minutes, and Check releases now.
export async function checkReleases(deps: Deps, where: Where, config: Config): Promise<string[]> {
  if (config.paused || !config.autoPost) {
    log("check_skipped", { reason: config.paused ? "paused" : "posting is off" });
    // Only a GitHub failure lets a release post by itself late, not this.
    if (config.home) await forgetReads();
    return [config.paused ? PAUSED : POSTING_OFF];
  }
  return withLock(deps, where, config, [BUSY], (run) => (config.home ? checkHome(run) : checkCrossposts(run)));
}

// Posts a release, or brings its post in line with the notes; elsewhere,
// crossposts r/AutoGPT's post. No 24-hour limit.
export async function syncRelease(deps: Deps, where: Where, config: Config, tag: string): Promise<string> {
  if (config.paused) return PAUSED;
  if (!isPlatformTag(tag)) return NOT_A_TAG;
  return withLock(deps, where, config, BUSY, (run) => (config.home ? syncHome(run, tag) : syncCrosspost(run, tag)));
}

// Takes a release's post, or its crosspost, down until a sync. It works while
// the app is paused.
export async function removeRelease(deps: Deps, where: Where, config: Config, tag: string): Promise<string> {
  if (!isPlatformTag(tag)) return NOT_A_TAG;
  return withLock(deps, where, config, BUSY, (run) => (config.home ? removeHome(run, tag) : removeCrosspost(run, tag)));
}
