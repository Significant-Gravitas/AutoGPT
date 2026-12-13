import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { isLostOrganizationResponse } from "../lost-organization";

// The 403s the backend refuses a request's organization with, read from its
// own source (`get_request_context`, step 3), so rewording either side fails
// here, not as a removed member's app that keeps asking in the organization.
function organizationRefusals() {
  const source = readFileSync(
    resolve(
      dirname(fileURLToPath(import.meta.url)),
      "../../../../../autogpt_libs/autogpt_libs/auth/dependencies.py",
    ),
    "utf8",
  );
  const start = source.indexOf("# --- 3. validate OrgMember");
  const end = source.indexOf("# --- 4. team_id");
  expect(start, "step 3 of get_request_context").toBeGreaterThanOrEqual(0);
  expect(end, "step 4 after it").toBeGreaterThan(start);
  return Array.from(
    source.slice(start, end).matchAll(/status_code=403,\s*detail="([^"]+)"/g),
    (match) => match[1],
  );
}

describe("isLostOrganizationResponse", () => {
  it("recognises each refusal the backend gives a request's organization", () => {
    const refusals = organizationRefusals();

    // A new reason there needs a decision: does it end the organization for
    // this person?
    expect(refusals).toHaveLength(2);
    for (const detail of refusals) {
      expect(isLostOrganizationResponse(403, { detail }), detail).toBe(true);
    }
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
  });
});
