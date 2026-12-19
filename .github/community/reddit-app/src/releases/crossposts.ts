import { HOME_SUBREDDIT } from "../config";
import { errorText, log } from "../env";
import type { OwnPost } from "../reddit";
import * as notes from "./notes";
import { titleOf } from "./render";
import {
  FRESH_WINDOW,
  WATCH_WINDOW,
  appUsername,
  clearNote,
  heldByFilter,
  highlightPost,
  name,
  noteOnce,
  permalinkOf,
  postFlair,
  wearBotFlair,
  type Run,
} from "./run";
import { readCrossposts, saveCrosspost, type CrosspostRecord } from "./store";

// Every install outside the home subreddit. It crossposts the app account's
// own release posts in r/AutoGPT, and never reads GitHub.

// The release post's title. Other installs find r/AutoGPT's posts by it,
// including installs of older versions, so it never changes.
const TITLE_RE = /^AutoGPT Platform v[0-9]+\.[0-9]+\.[0-9]+ is out$/;

interface Crossposts extends Run {
  // Keyed by the id of r/AutoGPT's post.
  records: Map<string, CrosspostRecord>;
}

async function crossposts(run: Run): Promise<Crossposts> {
  return { ...run, records: await readCrossposts() };
}

function releaseName(title: string): string {
  return title.replace(/ is out$/, "");
}

async function save(run: Crossposts, original: string, record: CrosspostRecord): Promise<void> {
  run.records.set(original, record);
  await saveCrosspost(original, record);
}

// One post's failure doesn't stop the others; the next run tries again.
async function guard(run: Crossposts, title: string, work: () => Promise<void>): Promise<void> {
  try {
    await work();
  } catch (error) {
    log("crosspost_step_failed", { title, error: errorText(error) });
    run.done.push(`${releaseName(title)}: a step failed, and the app tries again on its next run.`);
  }
}

// The app's release posts in r/AutoGPT, and its posts in this subreddit,
// among its newest 100. A Reddit read; it never calls GitHub.
async function ownPosts(run: Crossposts): Promise<{ originals: OwnPost[]; here: OwnPost[] }> {
  const posts = await run.deps.reddit.ownPosts(await appUsername(run));
  const home = HOME_SUBREDDIT.toLowerCase();
  const here = run.where.subredditName.toLowerCase();
  return {
    originals: posts.filter((post) => post.subredditName.toLowerCase() === home && !post.crosspostOf && TITLE_RE.test(post.title)),
    here: posts.filter((post) => post.subredditName.toLowerCase() === here),
  };
}

// --- The schedule -------------------------------------------------------------

export async function checkCrossposts(base: Run): Promise<string[]> {
  const run = await crossposts(base);
  const now = run.deps.now();
  const { originals, here } = await ownPosts(run);
  // Oldest first, so crossposts go up in the order the releases came out.
  for (const original of [...originals].reverse()) {
    if (run.records.has(original.id) || original.removed || now - original.createdAt >= FRESH_WINDOW) continue;
    await guard(run, original.title, () => crosspost(run, original, here));
  }
  for (const [original, record] of [...run.records]) {
    if (record.status === "removed" || now - record.postedAt >= WATCH_WINDOW) continue;
    await guard(run, record.title, () => mirror(run, original, record));
  }
  log("crossposts_done", { actions: run.done.length });
  return run.done.length ? run.done : ["Nothing to do: the crossposts match r/AutoGPT's posts."];
}

async function crosspost(run: Crossposts, original: OwnPost, here: OwnPost[]): Promise<void> {
  const { reddit } = run.deps;
  const now = run.deps.now();
  const release = releaseName(original.title);
  // One the app made before a reinstall wiped the records, or whose answer
  // was lost.
  const existing = here.find((post) => post.crosspostOf === original.id);
  if (existing) {
    await save(run, original.id, {
      title: original.title,
      crosspost: existing.id,
      status: existing.removed ? "removed" : "posted",
      postedAt: now,
      highlighted: false,
    });
    log("crosspost_adopted", { original: original.id, crosspost: existing.id });
    run.done.push(`Found the crosspost of ${release} already here, and took it over.`);
    return;
  }

  const flair = await postFlair(run);
  let id: string;
  try {
    id = await reddit.crosspost(run.where.subredditName, original.id, original.title, flair.id);
  } catch (error) {
    // A subreddit that doesn't allow crossposts, or Reddit refusing an app's.
    log("crosspost_failed", { original: original.id, error: errorText(error) });
    run.done.push(`Reddit refused the crosspost of ${release}.`);
    await noteOnce(run, "crossposts-refused", "refused", notes.crosspostsRefused());
    return;
  }
  await clearNote("crossposts-refused");
  const record: CrosspostRecord = { title: original.title, crosspost: id, status: "posted", postedAt: now, highlighted: false };
  await save(run, original.id, record);
  log("crossposted", { original: original.id, crosspost: id });
  run.done.push(`Crossposted ${release} from r/AutoGPT.`);

  // The app's account is new here too, and Reddit's filters may hold it.
  try {
    const post = await reddit.readPost(id);
    if (post.removed && heldByFilter(post)) {
      await reddit.approve(id);
      log("approved", { crosspost: id, removedBy: post.removedBy ?? null });
    }
  } catch (error) {
    log("read_failed", { crosspost: id, error: errorText(error) });
  }
  const problems = [...(flair.problem ? [flair.problem] : []), ...(await wearBotFlair(run)), ...(await highlight(run, original.id, record))];
  if (problems.length && record.note !== "by-hand") {
    try {
      const message = notes.byHand(release, permalinkOf(run.where.subredditName, id), problems);
      await reddit.sendModNote(run.where.subredditId, message.subject, message.body);
      record.note = "by-hand";
      await save(run, original.id, record);
    } catch (error) {
      log("note_failed", { cause: "by-hand", error: errorText(error) });
    }
  }
}

// Takes a crosspost down while r/AutoGPT's post is removed, and puts it back
// when that post returns. A crosspost someone here took down stays down.
async function mirror(run: Crossposts, original: string, record: CrosspostRecord): Promise<void> {
  const { reddit } = run.deps;
  const release = releaseName(record.title);
  const home = await reddit.readPost(original);
  if (record.status === "posted" && home.removed) {
    if ((await reddit.readPost(record.crosspost)).removed) {
      record.status = "removed";
      await save(run, original, record);
      return;
    }
    await takeDown(run, original, record, "hidden");
    log("crosspost_hidden", { original, crosspost: record.crosspost });
    run.done.push(`r/AutoGPT's post for ${release} was removed, so its crosspost here is down too.`);
  } else if (record.status === "hidden" && !home.removed) {
    await reddit.approve(record.crosspost);
    record.status = "posted";
    await save(run, original, record);
    log("crosspost_restored", { original, crosspost: record.crosspost });
    run.done.push(`r/AutoGPT's post for ${release} is back, so its crosspost here is too.`);
  }
}

async function takeDown(run: Crossposts, original: string, record: CrosspostRecord, status: "hidden" | "removed"): Promise<void> {
  await run.deps.reddit.remove(record.crosspost);
  if (record.highlighted) {
    try {
      await run.deps.reddit.unhighlight(record.crosspost);
    } catch (error) {
      log("unhighlight_failed", { crosspost: record.crosspost, error: errorText(error) });
    }
    record.highlighted = false;
  }
  record.status = status;
  await save(run, original, record);
}

// In place of the app's highlight on an earlier crosspost.
async function highlight(run: Crossposts, original: string, record: CrosspostRecord): Promise<string[]> {
  const earlier = [...run.records].filter(([other, r]) => other !== original && r.highlighted);
  const result = await highlightPost(run, record.crosspost, earlier.map(([, r]) => r.crosspost));
  if (result.dropped) {
    for (const [other, r] of earlier) {
      r.highlighted = false;
      await save(run, other, r);
    }
  }
  if (result.highlighted) {
    record.highlighted = true;
    await save(run, original, record);
  }
  return result.problems;
}

// --- Moderators' menu items ----------------------------------------------------

// Crossposts r/AutoGPT's post for a tag, with no 24-hour limit, or puts its
// crosspost back.
export async function syncCrosspost(base: Run, tag: string): Promise<string> {
  const run = await crossposts(base);
  const title = titleOf(tag);
  const { originals, here } = await ownPosts(run);
  const original = originals.find((post) => post.title === title);
  if (!original) return `r/AutoGPT has no post for ${name(tag)} yet, so there's nothing to crosspost.`;
  if (original.removed) return `r/AutoGPT's post for ${name(tag)} is removed, so there's nothing to crosspost.`;
  const record = run.records.get(original.id);
  if (!record) {
    await crosspost(run, original, here);
    return run.done.join(" ");
  }
  const { reddit } = run.deps;
  const post = await reddit.readPost(record.crosspost);
  if (post.removed) await reddit.approve(record.crosspost);
  record.status = "posted";
  await save(run, original.id, record);
  log("crosspost_synced", { original: original.id, crosspost: record.crosspost, restored: post.removed });
  return post.removed ? `Put the crosspost of ${name(tag)} back.` : `${name(tag)} is already crossposted here.`;
}

export async function removeCrosspost(base: Run, tag: string): Promise<string> {
  const run = await crossposts(base);
  const title = titleOf(tag);
  const entry = [...run.records].find(([, record]) => record.title === title);
  if (!entry) return `No crosspost of ${name(tag)} is recorded here.`;
  const [original, record] = entry;
  if (record.status === "removed") return `The crosspost of ${name(tag)} is already removed.`;
  await takeDown(run, original, record, "removed");
  log("crosspost_removed", { original, crosspost: record.crosspost });
  return `Removed the crosspost of ${name(tag)}. Sync a release post puts it back.`;
}
