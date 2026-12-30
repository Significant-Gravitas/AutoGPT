import { reddit } from "@devvit/web/server";
import type { T2, T3, T5 } from "@devvit/web/shared";

// The Reddit calls the app makes, all as its own account. Tests replace this
// with a fake; @devvit/test doesn't fake moderation, flair or modmail.

export interface PostState {
  // Removed by anyone, held by a filter, or marked as spam.
  removed: boolean;
  // Who removed it, as Reddit's removedByCategory names it, such as
  // "moderator", "author" (the app, removing its own post) or "automod_filtered".
  removedBy?: string;
  permalink: string;
}

export interface OwnPost {
  id: string;
  subredditName: string;
  title: string;
  createdAt: number;
  removed: boolean;
  // The post this one is a crosspost of.
  crosspostOf?: string;
}

// Reddit refused a crosspost into the subreddit, as a subreddit that doesn't
// take crossposts does. Devvit reports a refused submission as "post
// submission failed:" and Reddit's messages. Their codes aren't in Devvit's
// docs or types, so a refusal is one whose messages name crossposts.
export class CrosspostRefused extends Error {}

export function isCrosspostRefusal(message: string): boolean {
  return /submission failed:.*crosspost/is.test(message);
}

export interface RedditApi {
  appUsername(): Promise<string>;
  postFlairId(subredditName: string, text: string): Promise<string | undefined>;
  userFlairId(subredditName: string, text: string): Promise<string | undefined>;
  setUserFlair(subredditName: string, username: string, flairTemplateId: string): Promise<void>;
  // Returns the new post's id.
  submit(subredditName: string, title: string, body: string, flairId?: string): Promise<string>;
  // Returns the new crosspost's id. Throws CrosspostRefused when Reddit
  // refuses it.
  crosspost(subredditName: string, postId: string, title: string, flairId?: string): Promise<string>;
  // The app account's own newest posts, up to 100, in every subreddit.
  ownPosts(username: string): Promise<OwnPost[]>;
  readPost(postId: string): Promise<PostState>;
  edit(postId: string, body: string): Promise<void>;
  approve(postId: string): Promise<void>;
  remove(postId: string): Promise<void>;
  highlightedPostIds(): Promise<string[]>;
  highlight(postId: string, until: Date): Promise<void>;
  unhighlight(postId: string): Promise<void>;
  canManagePosts(subredditName: string, userId: string): Promise<boolean>;
  sendModNote(subredditId: string, subject: string, body: string): Promise<void>;
}

function t3(postId: string): T3 {
  return (postId.startsWith("t3_") ? postId : `t3_${postId}`) as T3;
}

async function flairId(templates: Promise<{ id: string; text: string }[]>, text: string): Promise<string | undefined> {
  const wanted = text.trim().toLowerCase();
  return (await templates).find((template) => template.text.trim().toLowerCase() === wanted)?.id;
}

export const devvitReddit: RedditApi = {
  async appUsername() {
    const user = await reddit.getAppUser();
    if (!user) throw new Error("the app account could not be read");
    return user.username;
  },

  postFlairId(subredditName, text) {
    return flairId(reddit.getPostFlairTemplates(subredditName), text);
  },

  userFlairId(subredditName, text) {
    return flairId(reddit.getUserFlairTemplates(subredditName), text);
  },

  async setUserFlair(subredditName, username, flairTemplateId) {
    await reddit.setUserFlair({ subredditName, username, flairTemplateId });
  },

  async submit(subredditName, title, body, flairId) {
    const post = await reddit.submitPost({ subredditName, title, text: body, flairId });
    return post.id;
  },

  async crosspost(subredditName, postId, title, flairId) {
    try {
      const post = await reddit.crosspost({ subredditName, postId: t3(postId), title, flairId });
      return post.id;
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      if (isCrosspostRefusal(message)) throw new CrosspostRefused(message);
      throw error;
    }
  },

  async ownPosts(username) {
    const posts = await reddit.getPostsByUser({ username, sort: "new", limit: 100 }).all();
    return posts.map((post) => ({
      id: post.id,
      subredditName: post.subredditName,
      title: post.title,
      createdAt: post.createdAt.getTime(),
      removed: post.removed || post.spam || Boolean(post.removedByCategory),
      crosspostOf: post.crosspostParentId,
    }));
  },

  async readPost(postId) {
    const post = await reddit.getPostById(t3(postId));
    return {
      removed: post.removed || post.spam || Boolean(post.removedByCategory),
      removedBy: post.removedByCategory || undefined,
      permalink: `https://www.reddit.com${post.permalink}`,
    };
  },

  async edit(postId, body) {
    const post = await reddit.getPostById(t3(postId));
    await post.edit({ text: body });
  },

  async approve(postId) {
    await reddit.approve(t3(postId));
  },

  async remove(postId) {
    await reddit.remove(t3(postId), false);
  },

  async highlightedPostIds() {
    const subreddit = await reddit.getCurrentSubreddit();
    return (await subreddit.getHighlightedPosts()).map((item) => item.postId);
  },

  async highlight(postId, until) {
    const post = await reddit.getPostById(t3(postId));
    await post.highlight({ highlightLabelType: "ANNOUNCEMENT", highlightUntil: until });
  },

  async unhighlight(postId) {
    const post = await reddit.getPostById(t3(postId));
    await post.unhighlight();
  },

  async canManagePosts(subredditName, userId) {
    const user = await reddit.getUserById(userId as T2);
    const permissions = (await user?.getModPermissionsForSubreddit(subredditName)) ?? [];
    return permissions.some((permission) => permission === "all" || permission === "posts");
  },

  async sendModNote(subredditId, subject, body) {
    await reddit.modMail.createModNotification({ subject, bodyMarkdown: body, subredditId: subredditId as T5 });
  },
};
