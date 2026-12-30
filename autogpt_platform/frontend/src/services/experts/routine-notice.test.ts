import { expect, test } from "vitest";

import { splitNotice } from "./routine-notice";

test("cuts the server's notice where its sentences begin", () => {
  expect(
    splitNotice(
      "It runs on your usage in Acme Inc. Ltd, and everyone can read its runs. " +
        "It reads and writes its result, and sends or changes nothing. " +
        "It may use Dr. Reed (google). Before it uses these accounts it may search the web. " +
        "After that it can ask each account anything. An account that searches is closed. " +
        "Its instructions let it open acme.com, docs.acme.com.",
    ),
  ).toEqual([
    "It runs on your usage in Acme Inc. Ltd, and everyone can read its runs.",
    "It reads and writes its result, and sends or changes nothing.",
    "It may use Dr. Reed (google).",
    "Before it uses these accounts it may search the web.",
    "After that it can ask each account anything.",
    "An account that searches is closed.",
    "Its instructions let it open acme.com, docs.acme.com.",
  ]);
});
