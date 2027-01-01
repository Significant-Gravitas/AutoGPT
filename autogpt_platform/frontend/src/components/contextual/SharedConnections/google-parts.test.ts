import { describe, expect, it } from "vitest";

import { GOOGLE_ACCESS_SCOPES } from "@/lib/google-access";

import { GOOGLE_PERMISSIONS, whatGoogleAllows } from "./google-parts";

// `googleAccessScopes.contract.test.ts` holds that list to our Google steps, so
// a permission one of them starts to ask for can't be without words here.
it("has words for every permission our Google steps ask for", () => {
  expect(Object.keys(GOOGLE_PERMISSIONS).sort()).toEqual(
    [...GOOGLE_ACCESS_SCOPES].sort(),
  );
});

describe("whatGoogleAllows", () => {
  it.each([
    [null, "read and send your mail, and change your calendar"],
    [["gmail.readonly"], "read your mail"],
    [["gmail.send"], "send your mail"],
    [["gmail.modify"], "read and send your mail"],
    [
      ["gmail.readonly", "calendar.readonly"],
      "read your mail, and see your calendar",
    ],
    [["calendar", "calendar.readonly", "drive.file"], "change your calendar"],
    [
      ["drive.file"],
      "open and edit the files picked or made here in your Drive",
    ],
    [["gmail.labels"], null],
    [[], null],
  ])("says of %j: %s", (names, said) => {
    const scopes =
      names?.map((name) => `https://www.googleapis.com/auth/${name}`) ?? null;
    expect(whatGoogleAllows(scopes, "your")).toBe(said);
  });
});
