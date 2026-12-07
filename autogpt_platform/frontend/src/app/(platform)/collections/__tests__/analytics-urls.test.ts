import { getListCollectionRowsUrl } from "@/app/api/__generated__/endpoints/collections/collections";
import { maskRecordedRequest } from "@/services/analytics/posthog-replay-masking";
import { scrubURLSecrets } from "@/services/analytics/posthog-url-secrets";
import type { CaptureResult, CapturedNetworkRequest } from "posthog-js";
import { describe, expect, it } from "vitest";
import { whereParam } from "../components/CollectionTable/helpers";
import { rowsHref } from "../rowsHref";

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

  it("keeps out the values a drill-down link carries in a page view", () => {
    const link = `https://platform.agpt.co${rowsHref("c-1", [
      { field: "customer", op: "is", value: "Acme Holdings" },
    ])}`;

    const scrubbed = scrubURLSecrets({
      uuid: "019a-event",
      event: "$pageview",
      properties: { $current_url: link, $session_entry_url: link },
      $set_once: { $initial_current_url: link },
      timestamp: new Date("2026-12-07T12:00:00Z"),
    } as CaptureResult);

    expect(scrubbed?.properties.$current_url).toContain(
      "https://platform.agpt.co/collections/c-1?filter=",
    );
    expect(JSON.stringify(scrubbed)).not.toContain("Acme");
  });
});
