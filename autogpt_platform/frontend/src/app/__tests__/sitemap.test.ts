import type { ExpertTemplate } from "@/app/api/__generated__/models/expertTemplate";
import type { Pagination } from "@/app/api/__generated__/models/pagination";
import type { StoreAgent } from "@/app/api/__generated__/models/storeAgent";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { listExpertTemplates } from "@/app/api/__generated__/endpoints/experts/experts";
import { getV2ListStoreAgents } from "@/app/api/__generated__/endpoints/store/store";
import sitemap, { dynamic } from "../sitemap";

vi.mock("@/app/api/__generated__/endpoints/experts/experts", () => ({
  listExpertTemplates: vi.fn(),
}));

vi.mock("@/app/api/__generated__/endpoints/store/store", () => ({
  getV2ListStoreAgents: vi.fn(),
}));

const SITE_URL = "https://platform.agpt.co";

function template(overrides: Partial<ExpertTemplate>): ExpertTemplate {
  return {
    id: "expert-id",
    name: "Expert",
    avatar_url: null,
    role: "analyst",
    tagline: null,
    bio: null,
    skills: [],
    identity: "",
    voice_preferences: "",
    boundaries: "",
    protected_soul_rules: [],
    is_template: true,
    source_template_id: null,
    is_archived: false,
    workflows: [],
    ...overrides,
  };
}

function mockTemplates(templates: ExpertTemplate[]) {
  vi.mocked(listExpertTemplates).mockResolvedValue({
    data: templates,
    status: 200,
    headers: new Headers(),
  });
}

function storeAgent(creator: string, slug: string): StoreAgent {
  return {
    slug,
    agent_name: slug,
    agent_image: "",
    creator,
    creator_avatar: "",
    sub_heading: "",
    description: "",
    runs: 0,
    rating: 0,
    agent_graph_id: `${creator}-${slug}`,
  };
}

function agentsPage(
  agents: StoreAgent[],
  pagination: Pagination,
): Awaited<ReturnType<typeof getV2ListStoreAgents>> {
  return { data: { agents, pagination }, status: 200, headers: new Headers() };
}

function mockAgentPages(pages: StoreAgent[][]) {
  vi.mocked(getV2ListStoreAgents)
    .mockReset()
    .mockImplementation(async (params) => {
      const page = params?.page ?? 1;
      return agentsPage(pages[page - 1] ?? [], {
        total_items: pages.flat().length,
        total_pages: pages.length,
        current_page: page,
        page_size: 100,
      });
    });
}

function urlsOf(entries: Awaited<ReturnType<typeof sitemap>>): string[] {
  return entries.map((entry) => entry.url);
}

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_FRONTEND_BASE_URL", SITE_URL);
  vi.spyOn(console, "error").mockImplementation(() => {});
  mockAgentPages([]);
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe("sitemap", () => {
  test("lists the marketplace and one absolute URL per public expert", async () => {
    mockTemplates([
      template({ id: "d91d9897-5c65-45c6-ba16-0dd5c24404ac" }),
      template({ id: "7a25f32e-26e4-4a4e-9902-aed163e61c1d" }),
    ]);

    const urls = urlsOf(await sitemap());

    expect(urls).toEqual([
      `${SITE_URL}/marketplace`,
      `${SITE_URL}/marketplace/experts/d91d9897-5c65-45c6-ba16-0dd5c24404ac`,
      `${SITE_URL}/marketplace/experts/7a25f32e-26e4-4a4e-9902-aed163e61c1d`,
    ]);
  });

  test("builds URLs from getSiteUrl so dev and prod differ", async () => {
    vi.stubEnv("NEXT_PUBLIC_FRONTEND_BASE_URL", "https://dev-builder.agpt.co");
    mockTemplates([template({ id: "abc" })]);

    const urls = urlsOf(await sitemap());

    expect(urls).toEqual([
      "https://dev-builder.agpt.co/marketplace",
      "https://dev-builder.agpt.co/marketplace/experts/abc",
    ]);
    expect(urls.every((url) => new URL(url).protocol === "https:")).toBe(true);
  });

  test("excludes archived templates", async () => {
    mockTemplates([
      template({ id: "live" }),
      template({ id: "gone", is_archived: true }),
    ]);

    const urls = urlsOf(await sitemap());

    expect(urls).toContain(`${SITE_URL}/marketplace/experts/live`);
    expect(urls).not.toContain(`${SITE_URL}/marketplace/experts/gone`);
  });

  test("excludes rows that are not templates", async () => {
    mockTemplates([
      template({ id: "live" }),
      template({ id: "hired", is_template: false }),
    ]);

    const urls = urlsOf(await sitemap());

    expect(urls).toContain(`${SITE_URL}/marketplace/experts/live`);
    expect(urls).not.toContain(`${SITE_URL}/marketplace/experts/hired`);
  });

  test("renders on request and caches the expert list by fetch for an hour", async () => {
    mockTemplates([template({ id: "live" })]);

    await sitemap();

    expect(dynamic).toBe("force-dynamic");
    expect(listExpertTemplates).toHaveBeenCalledWith(undefined, {
      next: { revalidate: 3600 },
    });
  });

  test("still returns the static entries when the fetch throws", async () => {
    vi.mocked(listExpertTemplates).mockRejectedValue(new Error("backend down"));

    const urls = urlsOf(await sitemap());

    expect(urls).toEqual([`${SITE_URL}/marketplace`]);
    expect(console.error).toHaveBeenCalled();
  });

  test("still returns the static entries on a non-200 response", async () => {
    vi.mocked(listExpertTemplates).mockResolvedValue({
      data: { detail: [] },
      status: 422,
      headers: new Headers(),
    });

    const urls = urlsOf(await sitemap());

    expect(urls).toEqual([`${SITE_URL}/marketplace`]);
    expect(console.error).toHaveBeenCalled();
  });

  test("lists one URL per store agent after the experts", async () => {
    mockTemplates([template({ id: "expert-1" })]);
    mockAgentPages([
      [
        storeAgent("autogpt", "lead-finder-local-businesses"),
        storeAgent("toran", "product-launch-tracker"),
      ],
    ]);

    const urls = urlsOf(await sitemap());

    expect(urls).toEqual([
      `${SITE_URL}/marketplace`,
      `${SITE_URL}/marketplace/experts/expert-1`,
      `${SITE_URL}/marketplace/agent/autogpt/lead-finder-local-businesses`,
      `${SITE_URL}/marketplace/agent/toran/product-launch-tracker`,
    ]);
  });

  test("pages through every store agent, each page cached by fetch for an hour", async () => {
    mockTemplates([]);
    mockAgentPages([
      [storeAgent("autogpt", "first")],
      [storeAgent("autogpt", "second")],
      [storeAgent("toran", "third")],
    ]);

    const urls = urlsOf(await sitemap());

    expect(urls).toEqual([
      `${SITE_URL}/marketplace`,
      `${SITE_URL}/marketplace/agent/autogpt/first`,
      `${SITE_URL}/marketplace/agent/autogpt/second`,
      `${SITE_URL}/marketplace/agent/toran/third`,
    ]);
    expect(getV2ListStoreAgents).toHaveBeenCalledTimes(3);
    for (const page of [1, 2, 3]) {
      expect(getV2ListStoreAgents).toHaveBeenCalledWith(
        { sorted_by: "name", page, page_size: 100 },
        { next: { revalidate: 3600 } },
      );
    }
  });

  test("leaves out agents whose creator has no username", async () => {
    mockTemplates([]);
    mockAgentPages([
      [storeAgent("Needs Profile", "no-profile"), storeAgent("toran", "kept")],
    ]);

    const urls = urlsOf(await sitemap());

    expect(urls).toEqual([
      `${SITE_URL}/marketplace`,
      `${SITE_URL}/marketplace/agent/toran/kept`,
    ]);
  });

  test("keeps the agents listed before a page that fails", async () => {
    mockTemplates([template({ id: "expert-1" })]);
    vi.mocked(getV2ListStoreAgents)
      .mockReset()
      .mockResolvedValueOnce(
        agentsPage([storeAgent("autogpt", "first")], {
          total_items: 2,
          total_pages: 2,
          current_page: 1,
          page_size: 100,
        }),
      )
      .mockRejectedValueOnce(new Error("backend down"));

    const urls = urlsOf(await sitemap());

    expect(urls).toEqual([
      `${SITE_URL}/marketplace`,
      `${SITE_URL}/marketplace/experts/expert-1`,
      `${SITE_URL}/marketplace/agent/autogpt/first`,
    ]);
    expect(console.error).toHaveBeenCalled();
  });

  test("keeps the experts when the store agents request is refused", async () => {
    mockTemplates([template({ id: "expert-1" })]);
    vi.mocked(getV2ListStoreAgents).mockResolvedValue({
      data: { detail: [] },
      status: 422,
      headers: new Headers(),
    });

    const urls = urlsOf(await sitemap());

    expect(urls).toEqual([
      `${SITE_URL}/marketplace`,
      `${SITE_URL}/marketplace/experts/expert-1`,
    ]);
    expect(console.error).toHaveBeenCalled();
  });

  test("never lists private pages", async () => {
    mockTemplates([template({ id: "live" })]);

    const urls = urlsOf(await sitemap());
    const privatePrefixes = [
      "/copilot",
      "/library",
      "/settings",
      "/team",
      "/build",
      "/home",
      "/admin",
      "/profile",
    ];

    for (const url of urls) {
      const path = new URL(url).pathname;
      expect(privatePrefixes.some((p) => path.startsWith(p))).toBe(false);
    }
  });
});
