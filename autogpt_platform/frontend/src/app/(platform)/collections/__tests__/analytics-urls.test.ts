import { getListCollectionRowsUrl } from "@/app/api/__generated__/endpoints/collections/collections";
import { maskRecordedRequest } from "@/services/analytics/posthog-replay-masking";
import type { CapturedNetworkRequest } from "posthog-js";
import { describe, expect, it } from "vitest";
import { whereParam } from "../components/CollectionTable/helpers";

describe("a collection's URLs in a session replay", () => {
  it("keep out what a table's search and filter carry from its rows", () => {
    const path = getListCollectionRowsUrl("c-1", {
      search: "Acme Holdings",
      where: whereParam(
        [{ field: "customer", op: "is", value: "Globex Trading" }],
        "stage",
        ["Closed won"],
      ),
      limit: 50,
    });

    const { name } = maskRecordedRequest({
      name: `https://platform.agpt.co/api/proxy${path}`,
      entryType: "resource",
      initiatorType: "fetch",
    } as CapturedNetworkRequest);

    expect(name).toContain("/api/proxy/api/collections/c-1/rows?");
    expect(name).toContain("limit=50");
    for (const held of ["Acme", "Globex", "Closed"]) {
      expect(name).not.toContain(held);
    }
  });
});
