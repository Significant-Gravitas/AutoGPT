import { describe, expect, it } from "vitest";

import { ApiError } from "@/lib/autogpt-server-api/helpers";

import {
  OAUTH_ERROR_FLOW_CANCELED,
  OAUTH_ERROR_FLOW_TIMED_OUT,
  OAUTH_ERROR_POPUP_BLOCKED_NO_TAB,
  OAUTH_ERROR_UNSAFE_LOGIN_URL,
  OAUTH_ERROR_WINDOW_CLOSED,
} from "../oauth-popup";
import { callbackFailureOf, OAuthCallbackError } from "../oauth-callback";
import { inOneLine, serverNameOf, signInFailure } from "../sign-in-failure";

const AGAIN = "Nothing changed. Try again whenever you like.";
const ONE_AT_A_TIME = { replaceKey: "sign-in-failure" };
const UNFINISHED = {
  title: "The Google sign-in wasn't finished",
  description: AGAIN,
  ...ONE_AT_A_TIME,
};
const RED = {
  variant: "destructive",
  duration: Infinity,
  ...ONE_AT_A_TIME,
};
const DID_NOT_WORK = {
  title: "The Google sign-in didn't work",
  description: "Nothing changed. Please try again.",
  ...RED,
};

describe("What somebody reads whose sign-in came to nothing", () => {
  it.each([
    ["they closed the window", OAUTH_ERROR_WINDOW_CLOSED, UNFINISHED],
    [
      "no answer came in time",
      OAUTH_ERROR_FLOW_TIMED_OUT,
      {
        title: "The Google sign-in wasn't finished in time",
        description: AGAIN,
        duration: Infinity,
        ...ONE_AT_A_TIME,
      },
    ],
    [
      "the browser let no window open",
      OAUTH_ERROR_POPUP_BLOCKED_NO_TAB,
      {
        title: "Your browser blocked the sign-in window",
        description: "Allow pop-ups for this site, then try again.",
        ...RED,
      },
    ],
    [
      "the sign-in's address isn't a web address",
      OAUTH_ERROR_UNSAFE_LOGIN_URL,
      { ...DID_NOT_WORK, description: OAUTH_ERROR_UNSAFE_LOGIN_URL },
    ],
    ["the cause isn't known", "Failed to fetch", DID_NOT_WORK],
  ])("%s", (_, reason, message) => {
    expect(signInFailure(new Error(reason), "Google")).toEqual(message);
  });

  it.each([
    ["access_denied", UNFINISHED],
    ["user_cancelled_authorize", UNFINISHED],
    [
      "admin_policy_enforced",
      {
        title: "Google refused the sign-in",
        description:
          "Nothing changed. Try again, or sign in with another account.",
        ...RED,
      },
    ],
    ["temporarily_unavailable", DID_NOT_WORK],
    ["server_error", DID_NOT_WORK],
    ["invalid_client", DID_NOT_WORK],
    ["invalid_scope", DID_NOT_WORK],
    ["something_new", DID_NOT_WORK],
    [null, DID_NOT_WORK],
  ])("the service sent them back with %s", (code, message) => {
    const error = new OAuthCallbackError(callbackFailureOf(code), undefined);
    expect(signInFailure(error, "Google")).toEqual(message);
  });

  it("keeps what the callback page says itself", () => {
    const said = "Microsoft access was declined. Ask your administrator.";
    for (const reason of ["canceled", "failed"]) {
      expect(
        signInFailure(new OAuthCallbackError(reason, said), "Microsoft"),
      ).toMatchObject({
        title: "The Microsoft sign-in didn't work",
        description: said,
      });
    }
  });

  it("is nothing when they ended it on our own page", () => {
    const canceled = new Error(OAUTH_ERROR_FLOW_CANCELED);
    expect(signInFailure(canceled, "Google")).toBeNull();
  });

  it("keeps the reason our server gave", () => {
    const reason = "This account is already connected.";
    for (const error of [new ApiError(reason, 409, null), { detail: reason }]) {
      expect(signInFailure(error, "Google")).toEqual({
        ...DID_NOT_WORK,
        description: reason,
      });
    }
  });

  // An `ApiError` carries the body it was made of; without a sentence in it
  // its own message is the word for an object.
  it.each([
    [
      "a list of what didn't fit",
      [{ msg: "Field required" }, { msg: "Too short" }],
      "Field required, Too short",
    ],
    [
      "a message with a hint",
      { message: "Not set up yet.", hint: "Ask your administrator." },
      "Not set up yet. Ask your administrator.",
    ],
    ["a message alone", { message: "Not set up yet." }, "Not set up yet."],
    ["a code for the page", { code: 1 }, DID_NOT_WORK.description],
  ])("reads the reason out of %s", (_, detail, description) => {
    for (const error of [
      new ApiError(String(detail), 422, { detail }),
      { status: 422, detail },
    ])
      expect(signInFailure(error, "Google")).toEqual({
        ...DID_NOT_WORK,
        description,
      });
  });

  it("is one line where it stands in the page", () => {
    expect(inOneLine(signInFailure("?", "Google")!)).toBe(
      "The Google sign-in didn't work. Nothing changed. Please try again.",
    );
  });
});

it("names a server by its address", () => {
  expect(serverNameOf("https://mcp.example.com/sse?a=1")).toBe(
    "mcp.example.com",
  );
  expect(serverNameOf("mcp")).toBe("mcp");
});
