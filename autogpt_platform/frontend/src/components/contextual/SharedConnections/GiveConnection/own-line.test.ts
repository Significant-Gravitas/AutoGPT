import { expect, it } from "vitest";

import { kindInSentence, ownLine } from "./helpers";

const ME = "nadia@acme.test";
const SIGN_IN = {
  id: "1",
  provider: "linear",
  service: "linear",
  type: "oauth2" as const,
  title: "Linear",
  scopes: null,
  username: null,
  host: null,
};

it.each([
  ["a service's sign-in", SIGN_IN, "Signs in as you", "signs in as you"],
  [
    "an MCP server's, which doesn't say whose account it is",
    { ...SIGN_IN, provider: "mcp" },
    "A sign-in",
    "a sign-in",
  ],
  [
    "an MCP server's with an account",
    { ...SIGN_IN, provider: "mcp", username: "bot@acme.test" },
    "Signs in as bot@acme.test",
    "a sign-in",
  ],
])("says of one's own what it is: %s", (_, connection, line, inSentence) => {
  expect(ownLine(connection, ME)).toBe(line);
  expect(kindInSentence(connection, ME)).toBe(inSentence);
});
