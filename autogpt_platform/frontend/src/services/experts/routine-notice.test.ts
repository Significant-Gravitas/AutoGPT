import { expect, test } from "vitest";

import { splitNotice } from "./routine-notice";

// As the server words it: `_what_to_know` in team_expert_routines.py.
const USAGE =
  "It runs on your usage in Acme Inc. Ltd, and everyone in the team who can work with Dr. Reed can read its runs.";
const RESULT = "It reads and writes its result, and sends or changes nothing.";

test.each([
  [
    "with accounts and addresses",
    [
      USAGE,
      RESULT,
      "It may use Design wiki (notion), reports@acme.com (google).",
      "Before it uses these accounts it may search the web and open pages.",
      "After that it can ask each account anything, also with what it read in the others.",
      "An account that searches or looks things up on the web, opens pages or asks a model is closed from then on, like the web itself.",
      "Its instructions let it open acme.com, docs.acme.com.",
    ],
  ],
  ["without any", [USAGE, RESULT, "It may use no connected account."]],
])("cuts the server's notice where its sentences begin: %s", (_, sentences) => {
  expect(splitNotice(sentences.join(" "))).toEqual(sentences);
});
