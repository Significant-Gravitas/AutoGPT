import { expect, test } from "vitest";
import { senderNoteText } from "../helpers";

const SESSION = "3f2c1a9e-7b4d-4e8a-9c1b-2d3e4f5a6b7c";
const HREF = `/copilot?sessionId=${SESSION}`;

test.each([
  [
    "Otto, unnamed on the message",
    { expertId: null, expertName: null },
    undefined,
    "Note from Otto",
    "Open Otto's chat",
  ],
  [
    "an Expert the message names",
    { expertId: "expert-ari", expertName: "Ari" },
    undefined,
    "Note from Ari",
    "Open Ari's chat",
  ],
  [
    "an Expert the roster names",
    { expertId: "expert-ari", expertName: null },
    "Ari",
    "Note from Ari",
    "Open Ari's chat",
  ],
  [
    "an Expert nobody has named yet",
    { expertId: "expert-ari", expertName: null },
    undefined,
    "Note from an Expert",
    "Open their chat",
  ],
])("a note from %s", (_who, sender, resolved, heading, openLabel) => {
  expect(senderNoteText({ sessionId: SESSION, ...sender }, resolved)).toEqual({
    heading,
    openLabel,
    href: HREF,
  });
});
