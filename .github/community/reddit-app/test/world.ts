import { readFileSync } from "node:fs";
import { HOUR, type Deps } from "../src/env";
import { CrosspostRefused, type OwnPost, type PostState, type RedditApi } from "../src/reddit";
import { REPOSITORY } from "../src/github";
import { ENDPOINTS, handle } from "../src/router";

// GitHub's REST API and Reddit, in memory.

export const NOW = Date.parse("2026-12-19T12:00:00Z");
export const TAG = "autogpt-platform-beta-v0.12.5";
export const FIXTURES = new URL("../../../workflows/scripts/fixtures/release_notes/", import.meta.url);

export function fixture(version: string): string {
  return readFileSync(new URL(`${version}.md`, FIXTURES), "utf8");
}

export function highlightsNotes(...bullets: string[]): string {
  return `## ✨ Highlights\n\n${bullets.map((bullet) => `- ${bullet}`).join("\n")}\n\n---\n\n## 🔥 What's New?\n\n- **#3** - Fix a typo\n`;
}

export const NOTES = highlightsNotes("**Faster sign-up.** Fewer steps. (#1)", "**More tools.** Otto connects to more services. (#2)");

export interface FakeRelease {
  id: number;
  tag_name: string;
  body: string | null;
  draft: boolean;
  prerelease: boolean;
  created_at: string;
  published_at: string | null;
}

function json(data: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json", ...headers } });
}

export class FakeGitHub {
  // Newest first, as GitHub lists them.
  releases: FakeRelease[] = [];
  // An HTTP status every request gets, or "timeout" for no answer.
  failing: number | "timeout" | null = null;
  // Headers sent with a failing status, such as when to try again.
  failingHeaders: Record<string, string> = {};
  // Answer any request that has a token with 401.
  rejectTokens = false;
  // Tags the list leaves out while a read by tag still finds them.
  unlisted = new Set<string>();
  // Runs while a request is under way, as another run might.
  during: (() => Promise<void>) | null = null;
  requests: { url: string; headers: Record<string, string> }[] = [];
  #nextId = 1000;

  constructor(
    readonly clock: { now: number },
    readonly repository = REPOSITORY,
  ) {}

  add(tag: string, options: { notes?: string | null; hoursAgo?: number; prerelease?: boolean; draft?: boolean } = {}): FakeRelease {
    const when = new Date(this.clock.now - (options.hoursAgo ?? 1) * HOUR).toISOString().replace(/\.\d{3}Z$/, "Z");
    const release: FakeRelease = {
      id: this.#nextId++,
      tag_name: tag,
      body: options.notes === undefined ? NOTES : options.notes,
      draft: options.draft ?? false,
      prerelease: options.prerelease ?? false,
      created_at: when,
      published_at: options.draft ? null : when,
    };
    this.releases.unshift(release);
    return release;
  }

  release(tag: string): FakeRelease {
    const release = this.releases.find((item) => item.tag_name === tag);
    if (!release) throw new Error(`no release ${tag}`);
    return release;
  }

  remove(tag: string): void {
    this.releases = this.releases.filter((item) => item.tag_name !== tag);
  }

  fetch = async (input: string, init?: RequestInit): Promise<Response> => {
    const headers = { ...(init?.headers as Record<string, string>) };
    this.requests.push({ url: input, headers });
    await this.during?.();
    if (this.failing === "timeout") throw new TypeError("fetch failed");
    if (this.failing !== null) return json({ message: "API rate limit exceeded" }, this.failing, this.failingHeaders);
    if (this.rejectTokens && headers.Authorization) return json({ message: "Bad credentials" }, 401);
    const url = new URL(input);
    if (url.host !== "api.github.com") throw new Error(`unexpected host ${url.host}`);
    // Without a token GitHub shows no drafts.
    const visible = this.releases.filter((item) => !item.draft);
    if (url.pathname === `/repos/${this.repository}/releases`) {
      const listed = visible.filter((item) => !this.unlisted.has(item.tag_name));
      return json(listed.slice(0, Number(url.searchParams.get("per_page") ?? 30)));
    }
    const tags = `/repos/${this.repository}/releases/tags/`;
    if (url.pathname.startsWith(tags)) {
      const tag = decodeURIComponent(url.pathname.slice(tags.length));
      const release = visible.find((item) => item.tag_name === tag);
      return release ? json(release) : json({ message: "Not Found" }, 404);
    }
    return json({ message: "Not Found" }, 404);
  };
}

export interface FakePost {
  id: string;
  subredditName: string;
  author: string;
  title: string;
  body: string;
  flairId?: string;
  createdAt: number;
  removed: boolean;
  removedBy?: string;
  // The post this one is a crosspost of.
  crosspostOf?: string;
  edits: number;
}

export class FakeReddit implements RedditApi {
  // Oldest first.
  posts = new Map<string, FakePost>();
  // In display order.
  highlights: { postId: string; until: Date }[] = [];
  notes: { subredditId: string; subject: string; body: string }[] = [];
  postFlairs = [{ id: "flair-release", text: "Release" }];
  userFlairs = [{ id: "flair-bot", text: "Bot" }];
  userFlair = new Map<string, string>();
  moderators = new Set(["t2_testuser"]);
  username = "autogpt-official-bot";
  // Calls that throw. "submit-lost" posts, then throws, as if the answer was
  // lost. "crosspost-refused" is Reddit refusing crossposts here.
  failures = new Set<string>();
  // How a new post arrives: up (null), held with a removal category, or held
  // with none (undefined).
  heldBy: string | null | undefined = null;
  // Runs as the app takes a highlight off, as a moderator adding one might.
  duringUnhighlight: (() => void) | null = null;
  // Runs once the app has listed its posts, as a moderator acting then might.
  afterOwnPosts: (() => void) | null = null;
  calls: string[] = [];
  #nextPost = 1;

  constructor(readonly clock: { now: number }) {}

  #add(post: { subredditName: string; title: string; body: string; flairId?: string; crosspostOf?: string }): string {
    const id = `t3_p${this.#nextPost++}`;
    this.posts.set(id, {
      ...post,
      id,
      author: this.username,
      createdAt: this.clock.now,
      removed: this.heldBy !== null,
      removedBy: this.heldBy ?? undefined,
      edits: 0,
    });
    return id;
  }

  #step(call: string): void {
    this.calls.push(call);
    if (this.failures.has(call)) throw new Error(`${call} failed`);
  }

  post(postId: string): FakePost {
    const post = this.posts.get(postId);
    if (!post) throw new Error(`no post ${postId}`);
    return post;
  }

  // The posts the app made, oldest first.
  own(): FakePost[] {
    return [...this.posts.values()].filter((post) => post.author === this.username);
  }

  count(call: string): number {
    return this.calls.filter((made) => made === call).length;
  }

  async appUsername(): Promise<string> {
    this.#step("appUsername");
    return this.username;
  }

  async postFlairId(_subredditName: string, text: string): Promise<string | undefined> {
    this.#step("postFlairId");
    return this.postFlairs.find((flair) => flair.text.toLowerCase() === text.toLowerCase())?.id;
  }

  async userFlairId(_subredditName: string, text: string): Promise<string | undefined> {
    this.#step("userFlairId");
    return this.userFlairs.find((flair) => flair.text.toLowerCase() === text.toLowerCase())?.id;
  }

  async setUserFlair(_subredditName: string, username: string, flairTemplateId: string): Promise<void> {
    this.#step("setUserFlair");
    this.userFlair.set(username, flairTemplateId);
  }

  async submit(subredditName: string, title: string, body: string, flairId?: string): Promise<string> {
    this.#step("submit");
    const id = this.#add({ subredditName, title, body, flairId });
    if (this.failures.has("submit-lost")) throw new Error("no answer");
    return id;
  }

  async crosspost(subredditName: string, postId: string, title: string, flairId?: string): Promise<string> {
    this.#step("crosspost");
    if (this.failures.has("crosspost-refused")) throw new CrosspostRefused("post submission failed: crossposts aren't allowed here");
    this.post(postId);
    return this.#add({ subredditName, title, body: "", flairId, crosspostOf: postId });
  }

  async ownPosts(username: string): Promise<OwnPost[]> {
    this.#step("ownPosts");
    const listed = [...this.posts.values()]
      .filter((post) => post.author === username)
      .reverse()
      .slice(0, 100)
      .map(({ id, subredditName, title, createdAt, removed, crosspostOf }) => ({ id, subredditName, title, createdAt, removed, crosspostOf }));
    this.afterOwnPosts?.();
    return listed;
  }

  async readPost(postId: string): Promise<PostState> {
    this.#step("readPost");
    const post = this.post(postId);
    return {
      removed: post.removed,
      removedBy: post.removedBy,
      permalink: `https://www.reddit.com/r/${post.subredditName}/comments/${postId.slice(3)}/release/`,
    };
  }

  async edit(postId: string, body: string): Promise<void> {
    this.#step("edit");
    const post = this.post(postId);
    post.body = body;
    post.edits += 1;
  }

  async approve(postId: string): Promise<void> {
    this.#step("approve");
    const post = this.post(postId);
    post.removed = false;
    post.removedBy = undefined;
  }

  async remove(postId: string): Promise<void> {
    this.#step("remove");
    const post = this.post(postId);
    post.removed = true;
    // As on Reddit: every post the app removes is one it wrote.
    post.removedBy = "author";
  }

  async highlightedPostIds(): Promise<string[]> {
    this.#step("highlightedPostIds");
    return this.highlights.map((item) => item.postId);
  }

  async highlight(postId: string, until: Date): Promise<void> {
    this.#step("highlight");
    this.highlights = [...this.highlights.filter((item) => item.postId !== postId), { postId, until }];
  }

  async unhighlight(postId: string): Promise<void> {
    this.#step("unhighlight");
    this.highlights = this.highlights.filter((item) => item.postId !== postId);
    this.duringUnhighlight?.();
  }

  async canManagePosts(_subredditName: string, userId: string): Promise<boolean> {
    this.#step("canManagePosts");
    return this.moderators.has(userId);
  }

  async sendModNote(subredditId: string, subject: string, body: string): Promise<void> {
    this.#step("sendModNote");
    this.notes.push({ subredditId, subject, body });
  }
}

export interface World {
  clock: { now: number };
  github: FakeGitHub;
  reddit: FakeReddit;
  deps: Deps;
}

export function makeWorld(repository = REPOSITORY): World {
  const clock = { now: NOW };
  const github = new FakeGitHub(clock, repository);
  const reddit = new FakeReddit(clock);
  const deps: Deps = { fetch: github.fetch, now: () => clock.now, reddit };
  return { clock, github, reddit, deps };
}

// One run of the schedule, the given minutes after the last.
export async function tick(world: World, minutes = 15): Promise<void> {
  world.clock.now += minutes * 60_000;
  await handle(world.deps, ENDPOINTS.schedule, {});
}

export async function menu(world: World, path: string, body: unknown = {}): Promise<{ showToast?: unknown; showForm?: unknown }> {
  return (await handle(world.deps, path, body)) as { showToast?: unknown; showForm?: unknown };
}
