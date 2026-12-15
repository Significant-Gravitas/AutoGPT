import { describe, expect, it } from "vitest";
import { parseAdminMarketplaceSearchParams } from "../parseSearchParams";

describe("parseAdminMarketplaceSearchParams", () => {
  it("defaults to page 1 and all statuses when params are absent", () => {
    expect(parseAdminMarketplaceSearchParams({})).toEqual({
      page: 1,
      status: undefined,
    });
  });

  it("keeps a valid page and status", () => {
    expect(
      parseAdminMarketplaceSearchParams({ page: "3", status: "PENDING" }),
    ).toEqual({ page: 3, status: "PENDING" });
    // A page past the end already renders an empty table; keep it.
    expect(parseAdminMarketplaceSearchParams({ page: "99999" }).page).toBe(
      99999,
    );
  });

  it.each(["DRAFT", "PENDING", "APPROVED", "REJECTED"])(
    "keeps valid status %s",
    (status) => {
      expect(parseAdminMarketplaceSearchParams({ status }).status).toBe(status);
    },
  );

  it.each(["abc", "0", "-3", "", "1.5", "2abc", "2e3", " 2", "+2"])(
    "falls back to page 1 for invalid page=%s",
    (page) => {
      expect(parseAdminMarketplaceSearchParams({ page }).page).toBe(1);
    },
  );

  it.each(["bogus", "pending", "Pending", "ALL", "", "toString"])(
    "falls back to all statuses for invalid status=%s",
    (status) => {
      expect(
        parseAdminMarketplaceSearchParams({ status }).status,
      ).toBeUndefined();
    },
  );

  it("keeps the valid param when the other one is invalid", () => {
    expect(
      parseAdminMarketplaceSearchParams({ page: "-3", status: "PENDING" }),
    ).toEqual({ page: 1, status: "PENDING" });
    expect(
      parseAdminMarketplaceSearchParams({ page: "2", status: "bogus" }),
    ).toEqual({ page: 2, status: undefined });
  });
});
