import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  isLostOrganizationResponse,
  isLostTeamResponse,
  organizationRefusalMessage,
} from "../lost-organization";

const PLATFORM = resolve(
  dirname(fileURLToPath(import.meta.url)),
  "../../../../..",
);

function read(path: string) {
  return readFileSync(resolve(PLATFORM, path), "utf8");
}

// The value of a module-level string constant in Python source.
function constant(source: string, name: string) {
  const found = source.match(new RegExp(`^${name} = "([^"]+)"$`, "m"));
  expect(found, name).not.toBeNull();
  return found![1];
}

// The 403s the backend refuses a request's organization with, read from its
// own source (`get_request_context`, step 3; the paid-feature check reuses
// them), so rewording either side fails here, not as a removed member's app
// that keeps asking in the organization.
function organizationRefusals() {
  const source = read("autogpt_libs/autogpt_libs/auth/dependencies.py");
  const start = source.indexOf("# --- 3. validate OrgMember");
  const end = source.indexOf("# --- 4. team_id");
  expect(start, "step 3 of get_request_context").toBeGreaterThanOrEqual(0);
  expect(end, "step 4 after it").toBeGreaterThan(start);
  return Array.from(
    source.slice(start, end).matchAll(/status_code=403,\s*detail=([A-Z_]+)/g),
    (match) => constant(source, match[1]),
  );
}

// The paid-feature check's refusal in an archived organization, read from its
// own source.
function archivedRefusal() {
  const source = read("backend/backend/data/entitlement.py");
  const found = source.match(/"org_archived": "([^"]+)"/);
  expect(found, "the archived organization's refusal").not.toBeNull();
  return found![1];
}

// The 403 the backend refuses a request's team with, read from its own source
// (`get_request_context`, step 4).
function teamRefusal() {
  const source = read("autogpt_libs/autogpt_libs/auth/dependencies.py");
  const start = source.indexOf("# --- 4. team_id");
  const end = source.indexOf("# --- 5. build context");
  expect(start, "step 4 of get_request_context").toBeGreaterThanOrEqual(0);
  expect(end, "step 5 after it").toBeGreaterThan(start);
  const found = source
    .slice(start, end)
    .match(/status_code=403,\s*detail="([^"]+)"/);
  expect(found, "step 4's refusal").not.toBeNull();
  return found![1];
}

describe("isLostTeamResponse", () => {
  it("recognises the refusal the backend gives a request's team, which leaves the organization", () => {
    const detail = teamRefusal();

    expect(isLostTeamResponse(403, { detail })).toBe(true);
    expect(isLostOrganizationResponse(403, { detail })).toBe(false);
    expectReadable(organizationRefusalMessage(403, { detail }), detail);
    expect(isLostTeamResponse(404, { detail })).toBe(false);
  });
});

describe("isLostOrganizationResponse", () => {
  it("recognises each refusal the backend gives a request's organization", () => {
    const refusals = organizationRefusals();

    // A new reason there needs a decision: does it end the organization for
    // this person?
    expect(refusals).toHaveLength(2);
    for (const detail of refusals) {
      expect(isLostOrganizationResponse(403, { detail }), detail).toBe(true);
      expectReadable(organizationRefusalMessage(403, { detail }), detail);
    }
  });

  it("shows an archived organization's refusal without losing the organization", () => {
    const detail = archivedRefusal();

    expect(isLostOrganizationResponse(403, { detail })).toBe(false);
    expectReadable(organizationRefusalMessage(403, { detail }), detail);
  });

  it("leaves a refused team, another status and other refusals alone", () => {
    const notAMember = "User is not an active member of this organization";

    expect(
      isLostOrganizationResponse(403, {
        detail: "User is not an active member of this workspace",
      }),
    ).toBe(false);
    expect(isLostOrganizationResponse(404, { detail: notAMember })).toBe(false);
    expect(
      isLostOrganizationResponse(403, { detail: { code: "account_banned" } }),
    ).toBe(false);
    expect(isLostOrganizationResponse(403, null)).toBe(false);
    expect(
      organizationRefusalMessage(403, { detail: "Resource scope is inactive" }),
    ).toBeUndefined();
  });
});

// What a person reads for *detail*: there is something, and it doesn't speak
// of them in the third person, as the backend's words do.
function expectReadable(message: string | undefined, detail: string) {
  expect(message, detail).toBeDefined();
  expect(message, detail).not.toMatch(/\bUser\b/);
}
