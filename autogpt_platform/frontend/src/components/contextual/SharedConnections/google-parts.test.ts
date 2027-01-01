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
  const drive =
    "In your Drive they can open and edit the files picked or made here.";
  const all = "They can read and send your mail, and change your calendar";

  it.each([
    [null, all, drive],
    [["gmail.readonly"], "They can read your mail", undefined],
    [["gmail.send"], "They can send mail as you", undefined],
    [["gmail.modify"], "They can read and send your mail", undefined],
    [
      ["gmail.labels"],
      "They can see and change the labels in your mail",
      undefined,
    ],
    [["gmail.readonly", "gmail.labels"], "They can read your mail", undefined],
    [
      ["gmail.readonly", "calendar.readonly"],
      "They can read your mail, and see your calendar",
      undefined,
    ],
    [
      ["calendar", "calendar.readonly"],
      "They can change your calendar",
      undefined,
    ],
    [["gmail.readonly", "drive.file"], "They can read your mail", drive],
    [
      ["drive.file"],
      "They can open and edit the files picked or made here in your Drive",
      undefined,
    ],
    [["userinfo.email", "gmail.send"], "They can send mail as you", undefined],
    [["gmail.readonly", "contacts"], all, drive],
  ])("says of %j: %s", (names, text, detail) => {
    const scopes =
      names?.map((name) => `https://www.googleapis.com/auth/${name}`) ?? null;
    expect(whatGoogleAllows(scopes, { as: "you", your: "your" })).toEqual({
      text,
      detail,
    });
  });

  it("says nothing of a sign-in that allows nothing", () => {
    expect(
      whatGoogleAllows(["openid", "email"], { as: "you", your: "your" }),
    ).toBeNull();
  });

  it("names an account that isn't the person's own address", () => {
    const scopes = ["https://www.googleapis.com/auth/gmail.send"];
    expect(
      whatGoogleAllows(scopes, { as: "billing@acme.test", your: "its" })?.text,
    ).toBe("They can send mail as billing@acme.test");
  });
});
