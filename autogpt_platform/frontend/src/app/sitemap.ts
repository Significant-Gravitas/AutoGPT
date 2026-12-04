import { listExpertTemplates } from "@/app/api/__generated__/endpoints/experts/experts";
import { getV2ListStoreAgents } from "@/app/api/__generated__/endpoints/store/store";
import type { ExpertTemplate } from "@/app/api/__generated__/models/expertTemplate";
import type { StoreAgent } from "@/app/api/__generated__/models/storeAgent";
import { getSiteUrl } from "@/lib/metadata";
import type { MetadataRoute } from "next";

// Rendered on request: the frontend image is built without a reachable
// backend, so a prerendered sitemap would ship without expert pages and
// serve that for its whole first revalidation window. The expert list is
// instead cached by fetch for an hour once it has loaded successfully, so
// experts published or archived later appear or disappear without a deploy.
export const dynamic = "force-dynamic";

const EXPERT_LIST_REVALIDATE_SECONDS = 3600;
const AGENT_LIST_REVALIDATE_SECONDS = 3600;
const AGENT_PAGE_SIZE = 100;
// The store's stand-in creator for an agent whose creator has no username.
// The agent page route can't resolve it, so those agents are left out.
const NO_CREATOR_USERNAME = "Needs Profile";
const STATIC_PATHS = ["/marketplace"];

export default async function sitemap(): Promise<MetadataRoute.Sitemap> {
  const siteUrl = getSiteUrl();
  const [expertPaths, agentPaths] = await Promise.all([
    listPublicExpertPaths(),
    listPublicAgentPaths(),
  ]);
  const paths = [...STATIC_PATHS, ...expertPaths, ...agentPaths];

  return paths.map((path) => ({ url: new URL(path, siteUrl).toString() }));
}

async function listPublicExpertPaths(): Promise<string[]> {
  try {
    const response = await listExpertTemplates(undefined, {
      next: { revalidate: EXPERT_LIST_REVALIDATE_SECONDS },
    });
    if (response.status !== 200) {
      console.error(
        "sitemap: expert templates request failed",
        response.status,
      );
      return [];
    }
    return response.data
      .filter(isPublicTemplate)
      .map((template) => `/marketplace/experts/${template.id}`);
  } catch (error) {
    // Only 200 responses enter the fetch cache, so an outage is never kept:
    // the crawler still gets the static pages and the next request retries.
    console.error("sitemap: could not list expert templates", error);
    return [];
  }
}

function isPublicTemplate(template: ExpertTemplate): boolean {
  return template.is_template && !template.is_archived;
}

async function listPublicAgentPaths(): Promise<string[]> {
  const paths: string[] = [];
  try {
    for (let page = 1, totalPages = 1; page <= totalPages; page++) {
      // Unsorted, the store's order is unspecified and pages could overlap.
      const response = await getV2ListStoreAgents(
        { sorted_by: "name", page, page_size: AGENT_PAGE_SIZE },
        { next: { revalidate: AGENT_LIST_REVALIDATE_SECONDS } },
      );
      if (response.status !== 200) {
        console.error("sitemap: store agents request failed", response.status);
        break;
      }
      paths.push(
        ...response.data.agents
          .filter((agent) => agent.creator !== NO_CREATOR_USERNAME)
          .map(toAgentPath),
      );
      totalPages = response.data.pagination.total_pages;
    }
  } catch (error) {
    console.error("sitemap: could not list store agents", error);
  }
  return paths;
}

function toAgentPath(agent: StoreAgent): string {
  return `/marketplace/agent/${encodeURIComponent(agent.creator)}/${encodeURIComponent(agent.slug)}`;
}
