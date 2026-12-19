import { readFileSync } from "node:fs";
import { HOUR, type Deps, type Where } from "../src/env";
import type { PostState, RedditApi } from "../src/reddit";
import { REPOSITORY } from "../src/releases/render";
import { ENDPOINTS, handle } from "../src/router";

// GitHub's REST API and one subreddit, in memory.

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

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });
}

export class FakeGitHub {
  // Newest first, as GitHub lists them.
  releases: FakeRelease[] = [];
  // An HTTP status every request gets, or "timeout" for no answer.
  failing: number | "timeout" | null = null;
  // Tags the list leaves out while a read by tag still finds them.
  unlisted = new Set<string>();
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
    this.requests.push({ url: input, headers: { ...(init?.headers as Record<string, string>) } });
    if (this.failing === "timeout") throw new TypeError("fetch failed");
    if (this.failing !== null) return json({ message: "API rate limit exceeded" }, this.failing);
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
  removed: boolean;
  removedBy?: string;
  edits: number;
}

export class FakeReddit implements RedditApi {
  posts = new Map<string, FakePost>();
  // In display order.
  highlights: { postId: string; until: Date }[] = [];
  notes: { subredditId: string; subject: string; body: string }[] = [];
  postFlairs = [{ id: "flair-release", text: "Release" }];
  userFlairs = [{ id: "flair-bot", text: "Bot" }];
  userFlair = new Map<string, string>();
  moderators = new Set(["t2_testuser"]);
  username = "autogpt-releases";
  // Calls that throw. "submit-lost" posts, then throws, as if the answer was lost.
  failures = new Set<string>();
  // How a new post arrives: up, or held by a filter.
  heldBy: string | null = null;
  calls: string[] = [];
  #nextPost = 1;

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
    const id = `t3_p${this.#nextPost++}`;
    this.posts.set(id, {
      id,
      subredditName,
      author: this.username,
      title,
      body,
      flairId,
      removed: this.heldBy !== null,
      removedBy: this.heldBy ?? undefined,
      edits: 0,
    });
    if (this.failures.has("submit-lost")) throw new Error("no answer");
    return id;
  }

  async findOwnPost(subredditName: string, username: string, title: string): Promise<string | undefined> {
    this.#step("findOwnPost");
    return [...this.posts.values()]
      .reverse()
      .find((post) => post.author === username && post.subredditName.toLowerCase() === subredditName.toLowerCase() && post.title === title)?.id;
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
    post.removedBy = "moderator";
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
  where: Where;
}

export function makeWorld(repository = REPOSITORY): World {
  const clock = { now: NOW };
  const github = new FakeGitHub(clock, repository);
  const reddit = new FakeReddit();
  const deps: Deps = { fetch: github.fetch, now: () => clock.now, reddit };
  return { clock, github, reddit, deps, where: { subredditName: "testsub", subredditId: "t5_testsub" } };
}

// One run of the schedule, the given minutes after the last.
export async function tick(world: World, minutes = 15): Promise<void> {
  world.clock.now += minutes * 60_000;
  await handle(world.deps, ENDPOINTS.schedule, {});
}

export async function menu(world: World, path: string, body: unknown = {}): Promise<{ showToast?: unknown; showForm?: unknown }> {
  return (await handle(world.deps, path, body)) as { showToast?: unknown; showForm?: unknown };
}
