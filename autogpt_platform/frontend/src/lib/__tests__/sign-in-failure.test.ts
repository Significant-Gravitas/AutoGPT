import { describe, expect, it } from "vitest";

import { ApiError } from "@/lib/autogpt-server-api/helpers";

import {
  OAUTH_ERROR_FLOW_CANCELED,
  OAUTH_ERROR_FLOW_TIMED_OUT,
  OAUTH_ERROR_POPUP_BLOCKED_NO_TAB,
  OAUTH_ERROR_WINDOW_CLOSED,
} from "../oauth-popup";
import {
  inOneLine,
  reportedByService,
  serverNameOf,
  signInFailure,
} from "../sign-in-failure";

const AGAIN = "Nothing changed. Try again whenever you like.";
const UNFINISHED = {
  title: "The Google sign-in wasn't finished",
  description: AGAIN,
};
const RED = { variant: "destructive", duration: Infinity };
const DID_NOT_WORK = {
  title: "The Google sign-in didn't work",
  description: "Nothing changed. Please try again.",
  ...RED,
};

describe("What somebody reads whose sign-in came to nothing", () => {
  it.each([
    ["they closed the window", OAUTH_ERROR_WINDOW_CLOSED, UNFINISHED],
    [
      "they canceled at the service",
      reportedByService("access_denied"),
      UNFINISHED,
    ],
    [
      "no answer came in time",
      OAUTH_ERROR_FLOW_TIMED_OUT,
      {
        title: "The Google sign-in wasn't finished in time",
        description: AGAIN,
        duration: Infinity,
      },
    ],
    [
      "the service refused",
      reportedByService("server_error"),
      {
        title: "Google refused the sign-in",
        description:
          "Nothing changed. Try again, or sign in with another account.",
        ...RED,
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
      "the service sent neither a code nor a reason",
      reportedByService(null),
      DID_NOT_WORK,
    ],
    ["the cause isn't known", "Failed to fetch", DID_NOT_WORK],
  ])("%s", (_, reason, message) => {
    expect(signInFailure(new Error(reason), "Google")).toEqual(message);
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
