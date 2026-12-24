import { describe, expect, it } from "vitest";

import { roleCapabilitiesMarkdown } from "../roleAccess";

describe("the role picker's description of each role", () => {
  it("gives a billing manager everything a member can do, and billing", () => {
    expect(roleCapabilitiesMarkdown("billing_manager")).toBe(
      "**Billing manager**\n\n- Everything a member can do\n- Manage billing",
    );
  });

  it("describes admin and billing the same way, on top of an admin", () => {
    expect(roleCapabilitiesMarkdown("admin_billing")).toBe(
      "**Admin & billing**\n\n- Everything an admin can do\n- Manage billing",
    );
  });
});
