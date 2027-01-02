import { expect, test } from "vitest";

import { splitNotice } from "./routine-notice";

// As the server words it: `_what_to_know` in team_expert_routines.py.
const USAGE =
  "It runs on your usage in Acme Inc. Ltd, and everyone in the team who can work with Dr. Reed can read its runs.";
const RESULT = "It reads and writes its result, and sends or changes nothing.";

test.each([
  [
    "with connections and addresses",
    [
      USAGE,
      RESULT,
      "It may use Design wiki (Notion), reports@acme.com (Google).",
      "Before it uses these connections it may search the web and open pages.",
      "After that it can ask each one anything, also with what it read in the others.",
      "Its connections that search or look things up on the web, open pages or ask a model are closed from then on, like the web itself.",
      "Its instructions let it open acme.com, docs.acme.com.",
    ],
  ],
  ["without any", [USAGE, RESULT, "It may use no connection."]],
])("cuts the server's notice where its sentences begin: %s", (_, sentences) => {
  expect(splitNotice(sentences.join(" "))).toEqual(sentences);
});
