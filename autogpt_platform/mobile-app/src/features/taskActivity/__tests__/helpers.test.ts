import type { Expert } from "@/lib/api/experts";
import { OTTO_AVATAR_URL, OTTO_NAME, OTTO_TINT } from "@/lib/otto";

import { activityIdentity, chatLink, registrationKey } from "../helpers";

function expert(id: string, name: string): Expert {
  return {
    id,
    name,
    role: "Finance",
    job_title: null,
    avatar_url: "https://example.com/a.png",
    tagline: "Keeps the books",
    categories: [],
    last_run_at: null,
    last_run_status: null,
    schedules_paused_at: null,
    setup_status: "ready",
    source_template_id: null,
  };
}

test("shows Otto on a chat with no expert", () => {
  expect(activityIdentity(null, undefined)).toEqual({
    name: OTTO_NAME,
    avatarUrl: OTTO_AVATAR_URL,
    tint: OTTO_TINT,
  });
});

test("shows the chat's expert by name and picture", () => {
  const identity = activityIdentity("e-2", [expert("e-1", "Ada"), expert("e-2", "Max")]);

  expect(identity.name).toBe("Max");
  expect(identity.avatarUrl).toBe("https://example.com/a.png");
  expect(identity.tint).toMatch(/^#/);
});

test("says only 'Your expert' when the team list doesn't have them", () => {
  expect(activityIdentity("e-9", [expert("e-1", "Ada")])).toEqual({
    name: "Your expert",
    avatarUrl: null,
    tint: OTTO_TINT,
  });
});

test("links to the chat through the app's own route", () => {
  expect(chatLink("chat 1/2")).toBe("autogpt-app://chat/chat%201%2F2");
});

test("keys a registration by activity, token and previews choice", () => {
  expect(registrationKey("a", "t", true)).not.toBe(registrationKey("a", "t", false));
});
