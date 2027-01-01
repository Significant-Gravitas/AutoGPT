import { expect, it } from "vitest";

import { GOOGLE_ACCESS_SCOPES } from "@/lib/google-access";

import { withoutWhat } from "./google-parts";
import { whatGoogleAllows } from "./google-reach";

const YOURS = { as: "you", your: "your" };
const PICKED =
  "In your Drive they can open, edit and delete the files picked or made here.";
const TRASH = "They can move your mail to the trash.";
const MORE = "They can also do things at Google that aren't listed here.";

const scopesOf = (names: string[]) =>
  names.map((name) =>
    name.startsWith("https") ? name : `https://www.googleapis.com/auth/${name}`,
  );

it.each([
  // Mail and calendar
  [["gmail.readonly"], "They can read your mail", undefined],
  [["gmail.send"], "They can send mail as you", undefined],
  [["gmail.compose"], "They can send mail as you", undefined],
  [["gmail.modify"], "They can read and send your mail", TRASH],
  [
    ["gmail.modify", "drive.file"],
    "They can read and send your mail",
    `${TRASH} ${PICKED}`,
  ],
  [
    ["gmail.modify", "https://mail.google.com/"],
    "They can read, send and delete your mail",
    undefined,
  ],
  [
    ["gmail.labels"],
    "They can see and change the labels in your mail",
    undefined,
  ],
  [
    ["https://mail.google.com/"],
    "They can read, send and delete your mail",
    undefined,
  ],
  [["calendar"], "They can change your calendar", undefined],
  [["calendar.events"], "They can change your calendar", undefined],
  [["calendar.readonly"], "They can see your calendar", undefined],
  [
    ["gmail.readonly", "calendar.readonly"],
    "They can read your mail, and see your calendar",
    undefined,
  ],
  // Drive, beside something else and alone
  [["gmail.readonly", "drive.file"], "They can read your mail", PICKED],
  [
    ["gmail.readonly", "drive.file", "drive"],
    "They can read your mail",
    "In your Drive they can open, edit and delete every file.",
  ],
  [
    ["gmail.readonly", "drive.readonly"],
    "They can read your mail",
    "In your Drive they can open every file.",
  ],
  [
    ["drive.file"],
    "They can open, edit and delete the files picked or made here in your Drive",
    undefined,
  ],
  [
    ["gmail.readonly", "drive.readonly", "drive.file"],
    "They can read your mail",
    "In your Drive they can open every file, and edit and delete the ones picked or made here.",
  ],
  [
    ["drive"],
    "They can open, edit and delete every file in your Drive",
    undefined,
  ],
  [["drive.readonly"], "They can open every file in your Drive", undefined],
  [
    ["drive.readonly", "drive.file"],
    "They can open every file in your Drive, and edit and delete the ones picked or made here",
    undefined,
  ],
  // What our steps asked for until December 2025
  [
    ["drive.file", "spreadsheets"],
    "They can open, edit and delete the files picked or made here in your Drive",
    "They can open and edit all your Google Sheets.",
  ],
  [
    ["spreadsheets", "documents"],
    "They can open and edit all your Google Sheets and Docs",
    undefined,
  ],
  [
    ["spreadsheets", "documents.readonly"],
    "They can open and edit all your Google Sheets",
    "They can open all your Google Docs.",
  ],
  [
    ["drive", "spreadsheets", "documents"],
    "They can open, edit and delete every file in your Drive",
    undefined,
  ],
  [
    ["drive.readonly", "spreadsheets.readonly"],
    "They can open every file in your Drive",
    undefined,
  ],
  // What there are no words for
  [["gmail.readonly", "contacts"], "They can read your mail", MORE],
  [
    ["gmail.metadata"],
    "They can do things at Google that aren't listed here",
    undefined,
  ],
  [["openid", "gmail.send"], "They can send mail as you", MORE],
])("says all that %j allow", (names, text, detail) => {
  expect(whatGoogleAllows(scopesOf(names), YOURS)).toEqual({ text, detail });
});

it.each([[null], [[]]])(
  "can't tell of %j, and says the most it may be",
  (scopes) => {
    expect(whatGoogleAllows(scopes, YOURS)).toEqual({
      text: "We can't tell what this account allows",
      detail:
        "They may be able to do everything in it: read, send and delete your mail, change your calendar, and open, edit and delete every file in your Drive.",
    });
  },
);

it("says nothing of a sign-in that only says who it is", () => {
  expect(whatGoogleAllows(["openid", "email"], YOURS)).toBeNull();
});

it("has words for everything our steps ask for", () => {
  const said = whatGoogleAllows([...GOOGLE_ACCESS_SCOPES], YOURS);
  expect(said).toEqual({
    text: "They can read and send your mail, and change your calendar",
    detail: `${TRASH} ${PICKED}`,
  });
});

it("names an account that isn't the person's own address", () => {
  const scopes = scopesOf(["gmail.send", "drive"]);
  expect(
    whatGoogleAllows(scopes, { as: "billing@acme.test", your: "its" }),
  ).toEqual({
    text: "They can send mail as billing@acme.test",
    detail: "In its Drive they can open, edit and delete every file.",
  });
});

it.each([
  [["gmail.readonly", "calendar"], " · without Drive"],
  [["gmail.readonly", "calendar", "drive"], ""],
  [["gmail.readonly", "calendar", "drive.readonly"], ""],
  [["https://mail.google.com/", "calendar", "drive.file"], ""],
])("doesn't call an account with %j without what it reaches", (names, said) => {
  const scopes = scopesOf(names);
  expect(
    withoutWhat({ id: "1", provider: "google", type: "oauth2", scopes }),
  ).toBe(said);
});
