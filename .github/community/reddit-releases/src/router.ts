import { context } from "@devvit/web/server";
import type { Form, UiResponse } from "@devvit/web/shared";
import { errorText, log, type Deps, type Where } from "./env";
import { readConfig } from "./releases/config";
import { checkReleases, removeRelease, syncRelease } from "./releases/posts";

// The endpoints devvit.json names. Each answers a POST with JSON.
export const ENDPOINTS = {
  schedule: "/internal/scheduler/check-releases",
  syncMenu: "/internal/menu/sync-release",
  removeMenu: "/internal/menu/remove-release",
  checkMenu: "/internal/menu/check-releases",
  syncForm: "/internal/form/sync-release",
  removeForm: "/internal/form/remove-release",
};

const TAG_FIELD = {
  type: "string",
  name: "tag",
  label: "Release tag",
  helpText: "Such as autogpt-platform-beta-v0.12.5",
  required: true,
} as const;

export const SYNC_FORM: Form = {
  title: "Sync a release post",
  description: "Posts the release, or brings its post in line with the release notes. There's no 24-hour limit.",
  acceptLabel: "Sync",
  fields: [TAG_FIELD],
};

export const REMOVE_FORM: Form = {
  title: "Remove a release post",
  description: "Removes the release's post. A sync puts it back.",
  acceptLabel: "Remove",
  fields: [TAG_FIELD],
};

function toast(text: string): UiResponse {
  return { showToast: text };
}

function tagFrom(body: unknown): string {
  const tag = typeof body === "object" && body !== null ? (body as Record<string, unknown>).tag : undefined;
  return typeof tag === "string" ? tag.trim() : "";
}

// Menu items show only to moderators; the server checks again.
async function forModerators(deps: Deps, where: Where, work: () => Promise<UiResponse>): Promise<UiResponse> {
  try {
    const userId = context.userId;
    if (!userId || !(await deps.reddit.canManagePosts(where.subredditName, userId))) {
      return toast("Only moderators who can manage posts can do this.");
    }
    return await work();
  } catch (error) {
    log("menu_failed", { error: errorText(error) });
    return toast("Something went wrong. The app's log has the details.");
  }
}

// The response for a known endpoint, or null for any other path.
export async function handle(deps: Deps, path: string, body: unknown): Promise<object | null> {
  const where: Where = { subredditName: context.subredditName, subredditId: context.subredditId };
  switch (path) {
    case ENDPOINTS.schedule:
      try {
        await checkReleases(deps, where, await readConfig(where.subredditName));
      } catch (error) {
        log("check_failed", { error: errorText(error) });
      }
      return {};
    case ENDPOINTS.syncMenu:
      return forModerators(deps, where, async () => ({ showForm: { name: "syncRelease", form: SYNC_FORM } }));
    case ENDPOINTS.removeMenu:
      return forModerators(deps, where, async () => ({ showForm: { name: "removeRelease", form: REMOVE_FORM } }));
    case ENDPOINTS.checkMenu:
      return forModerators(deps, where, async () =>
        toast((await checkReleases(deps, where, await readConfig(where.subredditName))).join(" ")),
      );
    case ENDPOINTS.syncForm:
      return forModerators(deps, where, async () =>
        toast(await syncRelease(deps, where, await readConfig(where.subredditName), tagFrom(body))),
      );
    case ENDPOINTS.removeForm:
      return forModerators(deps, where, async () =>
        toast(await removeRelease(deps, where, await readConfig(where.subredditName), tagFrom(body))),
      );
    default:
      return null;
  }
}
