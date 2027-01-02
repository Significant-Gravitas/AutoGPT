import { expect, it } from "vitest";

import { accountLine } from "./helpers";

const SERVER = {
  id: "mcp-1",
  provider: "mcp",
  service: "tools",
  service_name: "Tools",
  type: "oauth2" as const,
  title: "MCP: tools.test",
  scopes: null,
  username: null,
  host: "https://tools.test/mcp",
  is_managed: false,
};

it.each([
  ["a sign-in", {}, "tools.test · a sign-in"],
  [
    "a sign-in with an account",
    { username: "design@acme.test" },
    "Signs in as design@acme.test",
  ],
  [
    "a pasted key",
    { mcp_auth_scheme: "bearer" as const },
    "tools.test · a key",
  ],
  [
    "a pasted login",
    { mcp_auth_scheme: "basic" as const },
    "tools.test · a username and password",
  ],
])("says of an MCP server what it is connected with: %s", (_, fields, line) => {
  expect(accountLine({ ...SERVER, ...fields })).toBe(line);
});
