import { HOME_SUBREDDIT } from "../config";
import { errorText, log } from "../env";
import { CrosspostRefused, type OwnPost, type PostState } from "../reddit";
import * as notes from "./notes";
import { compareVersions, titleOf } from "./render";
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
  putBack,
  wearBotFlair,
  type Run,
} from "./run";
import { readCrossposts, saveCrosspost, type CrosspostRecord } from "./store";

// Every install outside the home subreddit. It crossposts the app account's
// own release posts in r/AutoGPT, and never reads GitHub.

// The release post's title. Other installs find r/AutoGPT's posts by it,
// including installs of older versions, so it never changes.
const TITLE_RE = /^AutoGPT Platform (v[0-9]+\.[0-9]+\.[0-9]+) is out$/;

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

function versionOfTitle(title: string): string {
  return TITLE_RE.exec(title)?.[1] ?? "v0.0.0";
}

async function save(run: Crossposts, original: string, record: CrosspostRecord): Promise<void> {
  // As for a release's post: the note about a hold covers that hold only.
  if (!record.held) delete record.heldNoted;
  run.records.set(original, record);
  await saveCrosspost(original, record);
}

// Once per crosspost and cause.
async function note(run: Crossposts, original: string, record: CrosspostRecord, cause: string, message: notes.Note): Promise<void> {
  if (record.note !== cause) {
    try {
      await run.deps.reddit.sendModNote(run.where.subredditId, message.subject, message.body);
      record.note = cause;
      log("noted", { crosspost: record.crosspost, cause });
    } catch (error) {
      log("note_failed", { crosspost: record.crosspost, cause, error: errorText(error) });
    }
  }
  await save(run, original, record);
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
    // One the filters hold is watched as held, and modmail hears of it. The
    // post as read now wins over the listing: a moderator may have approved
    // it since.
    const state = existing.removed ? await reddit.readPost(existing.id) : null;
    const removed = state?.removed ?? existing.removed;
    const held = state !== null && state.removed && heldByFilter(state);
    const adopted: CrosspostRecord = {
      title: original.title,
      crosspost: existing.id,
      status: removed && !held ? "removed" : "posted",
      postedAt: now,
      highlighted: false,
      held,
    };
    await save(run, original.id, adopted);
    log("crosspost_adopted", { original: original.id, crosspost: existing.id, held });
    run.done.push(`Found the crosspost of ${release} already here, and took it over.`);
    if (state && held) await noteHeld(run, original.id, adopted, state.permalink);
    return;
  }

  const flair = await postFlair(run);
  let id: string;
  try {
    id = await reddit.crosspost(run.where.subredditName, original.id, original.title, flair.id);
  } catch (error) {
    log("crosspost_failed", { original: original.id, refused: error instanceof CrosspostRefused, error: errorText(error) });
    if (!(error instanceof CrosspostRefused)) {
      // Anything else, such as a timeout, only goes to the log.
      run.done.push(`Crossposting ${release} failed. The app tries again on its next run.`);
      return;
    }
    // A subreddit that doesn't take crossposts, or Reddit refusing an app's.
    run.done.push(`Reddit refused the crosspost of ${release}.`);
    await noteOnce(run, "crossposts-refused", "refused", notes.crosspostsRefused());
    return;
  }
  await clearNote("crossposts-refused");
  const record: CrosspostRecord = { title: original.title, crosspost: id, status: "posted", postedAt: now, highlighted: false, held: false };
  await save(run, original.id, record);
  log("crossposted", { original: original.id, crosspost: id });
  run.done.push(`Crossposted ${release} from r/AutoGPT.`);

  // The app's account is new here too, and Reddit's filters may hold the
  // crosspost. The app never approves it, and highlights it once a moderator
  // does.
  let up = true;
  try {
    const post = await reddit.readPost(id);
    up = !post.removed;
    if (post.removed && heldByFilter(post)) {
      record.held = true;
      log("held", { crosspost: id, removedBy: post.removedBy ?? null });
      run.done.push(`Reddit's filters are holding the crosspost of ${release}, for a moderator to approve.`);
      await noteHeld(run, original.id, record, post.permalink);
    }
  } catch (error) {
    log("read_failed", { crosspost: id, error: errorText(error) });
  }
  const problems = [...(flair.problem ? [flair.problem] : []), ...(await wearBotFlair(run))];
  if (up) problems.push(...(await highlight(run, original.id, record)));
  if (problems.length) {
    await note(run, original.id, record, "by-hand", notes.byHand(release, permalinkOf(run.where.subredditName, id), problems));
  }
}

// Takes a crosspost down while r/AutoGPT's post is removed, and puts it back
// when that post returns. A crosspost the filters hold waits for a moderator,
// and one someone here took down stays down.
async function mirror(run: Crossposts, original: string, record: CrosspostRecord): Promise<void> {
  const { reddit } = run.deps;
  const release = releaseName(record.title);
  let home: PostState | undefined;
  if (record.held) {
    const post = await reddit.readPost(record.crosspost);
    if (post.removed) {
      // A moderator here removed it from the mod queue: down until a sync.
      if (post.removedBy === "moderator") {
        Object.assign(record, { status: "removed", held: false });
        await save(run, original, record);
        log("crosspost_removed_by_others", { original, crosspost: record.crosspost });
      } else if (!record.heldNoted) {
        await noteHeld(run, original, record, post.permalink);
      }
      return;
    }
    home = await reddit.readPost(original);
    if (home.removed) {
      // Approved while r/AutoGPT's post is down: it comes down with it below,
      // so it doesn't take the highlight from the last release's crosspost.
      // Saved only with that, so a hide that fails leaves the hold to retry.
      record.held = false;
      log("approved_by_moderator", { crosspost: record.crosspost });
    } else {
      await approved(run, original, record);
    }
  }
  home ??= await reddit.readPost(original);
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
    const back = await putBack(run, record.crosspost, record.held, false);
    log("crosspost_restored", { original, crosspost: record.crosspost, result: back.result });
    if (back.result === "held") {
      // The filters hold it now. It waits for a moderator, watched as any
      // held crosspost is.
      Object.assign(record, { status: "posted", held: true });
      await noteHeld(run, original, record, back.post.permalink);
      return;
    }
    // Reddit, or a moderator here, removed it after the app took it down; the
    // app leaves that.
    record.status = back.result === "up" ? "posted" : "removed";
    await save(run, original, record);
    if (back.result === "up") run.done.push(`r/AutoGPT's post for ${release} is back, so its crosspost here is too.`);
  }
}

// Tells modmail the filters hold the crosspost, once. One that didn't go out
// goes again on the next run that finds it still held.
async function noteHeld(run: Crossposts, original: string, record: CrosspostRecord, permalink: string): Promise<void> {
  // A "held" cause left from an earlier hold doesn't cover this one.
  if (!record.heldNoted && record.note === "held") record.note = undefined;
  await note(run, original, record, "held", notes.held(releaseName(record.title), permalink));
  record.heldNoted = record.note === "held";
  await save(run, original, record);
}

// A moderator approved a crosspost the filters held. It gets the highlight it
// would have had when it went up.
async function approved(run: Crossposts, original: string, record: CrosspostRecord): Promise<void> {
  const release = releaseName(record.title);
  record.held = false;
  await save(run, original, record);
  log("approved_by_moderator", { crosspost: record.crosspost });
  run.done.push(`A moderator approved the crosspost of ${release}.`);
  const problems = await highlight(run, original, record);
  if (problems.length) {
    await note(run, original, record, "by-hand", notes.byHand(release, permalinkOf(run.where.subredditName, record.crosspost), problems));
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

// In place of the app's highlight on an earlier crosspost, when this is the
// newest release crossposted here.
async function highlight(run: Crossposts, original: string, record: CrosspostRecord): Promise<string[]> {
  const others = [...run.records].filter(([other]) => other !== original);
  const newest = others.every(([, r]) => compareVersions(versionOfTitle(r.title), versionOfTitle(record.title)) < 0);
  const earlier = others.filter(([, r]) => r.highlighted);
  const result = await highlightPost(
    run,
    record.crosspost,
    earlier.map(([, r]) => r.crosspost),
    newest,
  );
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
// crosspost back where the app may.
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
  const back = await putBack(run, record.crosspost, record.held, true);
  if (back.result === "removed") {
    record.status = "removed";
    await save(run, original.id, record);
    log("sync_refused", { original: original.id, crosspost: record.crosspost, removedBy: back.post.removedBy ?? null });
    return `Reddit removed the crosspost of ${name(tag)}, so the app can't put it back.`;
  }
  // A moderator approved the held crosspost since the app last looked, so it
  // gets the highlight it would have had.
  if (record.held && back.result === "up") await approved(run, original.id, record);
  Object.assign(record, { status: "posted", held: back.result === "held" });
  await save(run, original.id, record);
  log("crosspost_synced", { original: original.id, crosspost: record.crosspost, result: back.result, restored: back.restored });
  if (back.result === "held") return `The crosspost of ${name(tag)} is waiting for a moderator to approve it in the mod queue.`;
  return back.restored ? `Put the crosspost of ${name(tag)} back.` : `${name(tag)} is already crossposted here.`;
}

export async function removeCrosspost(base: Run, tag: string): Promise<string> {
  const run = await crossposts(base);
  const title = titleOf(tag);
  const entry = [...run.records].find(([, record]) => record.title === title);
  if (!entry) return `No crosspost of ${name(tag)} is recorded here.`;
  const [original, record] = entry;
  if (record.status === "removed") return `The crosspost of ${name(tag)} is already removed.`;
  // One the filters took since the app last looked stays held, so a sync
  // never approves it.
  const post = await run.deps.reddit.readPost(record.crosspost);
  if (post.removed && heldByFilter(post)) record.held = true;
  await takeDown(run, original, record, "removed");
  log("crosspost_removed", { original, crosspost: record.crosspost });
  return `Removed the crosspost of ${name(tag)}. Sync a release post puts it back.`;
}
