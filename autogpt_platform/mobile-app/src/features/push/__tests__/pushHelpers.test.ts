import { FRONTEND_URL } from "@/lib/env";

import { pushTarget, showsInForeground } from "../pushHelpers";

const SESSION = "0b6f3c1e-5d2a-4c8b-9f1e-2a3b4c5d6e7f";
const reply = { kind: "reply", href: `/copilot?sessionId=${SESSION}`, account: "a" };
const approval = { kind: "approval", href: "/library/agents/x/reviews", account: "a" };

it("opens the chat a reply belongs to", () => {
  expect(pushTarget(reply, "a")).toEqual({ kind: "chat", sessionID: SESSION });
});

it("opens Home for a notification that belongs to another account", () => {
  expect(pushTarget({ ...reply, account: "b" }, "a")).toEqual({ kind: "home" });
});

it("opens Home when nobody is signed in", () => {
  expect(pushTarget(reply, null)).toEqual({ kind: "home" });
});

it("opens Home for data it can't read", () => {
  expect(pushTarget(null, "a")).toEqual({ kind: "home" });
  expect(pushTarget({}, "a")).toEqual({ kind: "home" });
  expect(pushTarget({ href: "https://evil.example" }, "a")).toEqual({ kind: "home" });
  expect(pushTarget({ ...reply, kind: "other" }, "a")).toEqual({ kind: "home" });
  expect(pushTarget({ ...reply, href: "https://evil.example" }, "a")).toEqual({
    kind: "home",
  });
});

it("sends a workflow's review link to the web", () => {
  expect(pushTarget(approval, "a")).toEqual({
    kind: "web",
    url: `${FRONTEND_URL}/library/agents/x/reviews`,
  });
});

it("stays quiet for the chat on screen and shows everything else", () => {
  expect(showsInForeground(reply, `/chat/${SESSION}`, "a")).toBe(false);
  expect(showsInForeground(reply, "/", "a")).toBe(true);
  expect(showsInForeground(reply, "/chat/another", "a")).toBe(true);
  expect(showsInForeground(approval, `/chat/${SESSION}`, "a")).toBe(true);
});

it("stays quiet for a push that is not the signed-in account's", () => {
  expect(showsInForeground(reply, "/", "b")).toBe(false);
  expect(showsInForeground(reply, "/", null)).toBe(false);
  expect(showsInForeground(null, "/", "a")).toBe(false);
});
