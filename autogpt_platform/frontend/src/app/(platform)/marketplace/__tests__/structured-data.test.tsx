import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, test, vi } from "vitest";
import {
  AUTOGPT_ORGANIZATION,
  serializeStructuredData,
} from "@/lib/structured-data";
import MarketplacePage from "../(home)/page";

vi.mock("@/app/api/__generated__/endpoints/store/store", () => ({
  prefetchGetV2ListStoreAgentsQuery: vi.fn(async () => undefined),
  prefetchGetV2ListMarketplaceSkillsQuery: vi.fn(async () => undefined),
}));

vi.mock("../components/MainMarketplacePage/MainMarketplacePage", () => ({
  MainMarkeplacePage: () => null,
}));

describe("/marketplace", () => {
  test("serves the Organization node the home page serves, where crawlers can read it", async () => {
    const page = await MarketplacePage();
    const html = renderToStaticMarkup(
      <QueryClientProvider client={new QueryClient()}>
        {page}
      </QueryClientProvider>,
    );

    const scripts = [
      ...html.matchAll(/<script type="application\/ld\+json">(.*?)<\/script>/g),
    ];
    expect(scripts).toHaveLength(1);
    expect(scripts[0][1]).toBe(serializeStructuredData(AUTOGPT_ORGANIZATION));
  });
});
