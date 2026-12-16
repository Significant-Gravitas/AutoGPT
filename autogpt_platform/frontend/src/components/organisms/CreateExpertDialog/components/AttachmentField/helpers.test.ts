import { describe, expect, test } from "vitest";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { MarketplaceSkill } from "@/app/api/__generated__/models/marketplaceSkill";
import type { StoreAgent } from "@/app/api/__generated__/models/storeAgent";
import {
  combineSearchHits,
  failedAttachmentMessage,
  limitSearchHits,
  scoreSearchHit,
  MAX_ATTACHMENTS,
  MAX_SEARCH_RESULTS,
  toRaiseAttachments,
  updateScope,
  type AttachmentDraft,
  type SearchHit,
} from "./helpers";

const storeAgent = {
  slug: "seo-writer",
  agent_name: "SEO Blog Writer",
  agent_image: "",
  creator: "Acme",
  creator_avatar: "",
  sub_heading: "Writes posts",
  description: "",
  runs: 1,
  rating: 5,
  agent_graph_id: "graph-1",
} as StoreAgent;

const marketplaceSkill: MarketplaceSkill = {
  slug: "seo-playbook",
  name: "seo-playbook",
  // An acronym only survives because the API sends the author's own title;
  // deriving one from the slug would read "Seo playbook".
  title: "SEO Playbook",
  description: "An SEO playbook",
  categories: ["content"],
  required_providers: [],
  install_count: 3,
};

describe("attachment helpers", () => {
  test("combines marketplace and library workflows in workflows scope", () => {
    const hits = combineSearchHits({
      query: "seo",
      storeAgents: [storeAgent],
      libraryAgents: [{ id: "lib-1", name: "Local SEO" } as LibraryAgent],
      skills: [{ name: "seo-audit", description: "Audit pages" }],
      marketplaceSkills: [],
      scope: "workflows",
    });

    expect(hits.map((hit) => hit.subtitle)).toEqual([
      "Marketplace workflow",
      "Library workflow",
    ]);
  });

  test("combines marketplace and library skills, ignoring store agents", () => {
    const hits = combineSearchHits({
      query: "seo",
      storeAgents: [storeAgent],
      libraryAgents: [{ id: "lib-1", name: "Local SEO" } as LibraryAgent],
      skills: [
        { name: "seo-audit", description: "Audit pages" },
        { name: "unrelated", description: "Something else" },
      ],
      marketplaceSkills: [marketplaceSkill],
      scope: "skills",
    });

    expect(hits.map((hit) => hit.subtitle)).toEqual([
      "Library skill",
      "Marketplace skill",
    ]);
    expect(hits.map((hit) => hit.name)).not.toContain("SEO Blog Writer");
    expect(
      hits.find((hit) => hit.kind === "skill" && hit.source === "library")?.id,
    ).toBe("seo-audit");
  });

  test("addresses a marketplace skill by its slug, not a listing id", () => {
    const [hit] = combineSearchHits({
      query: "",
      storeAgents: [],
      libraryAgents: [],
      skills: [],
      marketplaceSkills: [marketplaceSkill],
      scope: "skills",
    });

    expect(hit.id).toBe("seo-playbook");
    expect(hit.name).toBe("SEO Playbook");
    expect(hit.kind).toBe("skill");
    expect(hit.source).toBe("marketplace");
  });

  test("keeps the user's own skills reachable when nothing is typed", () => {
    const hits = combineSearchHits({
      query: "",
      storeAgents: [],
      libraryAgents: [],
      skills: [{ name: "my-skill", description: "Mine" }],
      marketplaceSkills: [
        marketplaceSkill,
        { ...marketplaceSkill, slug: "cold-outreach", name: "Cold Outreach" },
        { ...marketplaceSkill, slug: "brand-voice", name: "Brand Voice" },
      ],
      scope: "skills",
    });

    expect(hits.map((hit) => hit.id)).toEqual([
      "my-skill",
      "seo-playbook",
      "cold-outreach",
      "brand-voice",
    ]);
  });

  test("keeps the user's own workflows in a list the marketplace could fill", () => {
    const hits = combineSearchHits({
      query: "",
      storeAgents: Array.from({ length: MAX_SEARCH_RESULTS }, (_, index) => ({
        ...storeAgent,
        agent_name: `Workflow ${index + 1}`,
        slug: `wf-${index + 1}`,
      })),
      libraryAgents: [
        { id: "lib-1", name: "Library 1" } as LibraryAgent,
        { id: "lib-2", name: "Library 2" } as LibraryAgent,
      ],
      skills: [],
      marketplaceSkills: [],
      scope: "workflows",
    });

    expect(hits).toHaveLength(MAX_SEARCH_RESULTS);
    expect(hits.slice(0, 4).map((hit) => hit.name)).toEqual([
      "Library 1",
      "Workflow 1",
      "Library 2",
      "Workflow 2",
    ]);
  });

  test("caps the skills listed when nothing is typed", () => {
    const hits = combineSearchHits({
      query: "",
      storeAgents: [],
      libraryAgents: [],
      skills: Array.from({ length: MAX_SEARCH_RESULTS + 2 }, (_, index) => ({
        name: `skill-${index + 1}`,
        description: "A skill",
      })),
      marketplaceSkills: [],
      scope: "skills",
    });

    expect(hits).toHaveLength(MAX_SEARCH_RESULTS);
    expect(hits[0].id).toBe("skill-1");
  });

  test("ranks search hits by relevance", () => {
    const hits: SearchHit[] = [
      {
        key: "1",
        name: "Content helper",
        subtitle: "Library skill",
        kind: "skill",
        source: "library",
        id: "content-helper",
        description: "General helper",
      },
      {
        key: "2",
        name: "seo-audit",
        subtitle: "Library skill",
        kind: "skill",
        source: "library",
        id: "seo-audit",
        description: "Audit pages",
      },
      {
        key: "3",
        name: "Writer",
        subtitle: "Library skill",
        kind: "skill",
        source: "library",
        id: "writer",
        description: "seo templates",
      },
      {
        key: "4",
        name: "Unrelated",
        subtitle: "Library skill",
        kind: "skill",
        source: "library",
        id: "unrelated",
        description: "Nothing here",
      },
    ];

    expect(scoreSearchHit(hits[1], "seo")).toBeGreaterThan(
      scoreSearchHit(hits[0], "seo"),
    );
    expect(limitSearchHits(hits, "seo").map((hit) => hit.id)).toEqual([
      "seo-audit",
      "writer",
      "content-helper",
      "unrelated",
    ]);
  });

  test("maps drafts to the raise payload shape", () => {
    expect(
      toRaiseAttachments([
        {
          kind: "workflow",
          source: "marketplace",
          id: "listing-1",
          name: "SEO Blog Writer",
          marketplaceKey: "acme/seo-writer",
        },
      ]),
    ).toEqual([{ kind: "workflow", source: "marketplace", id: "listing-1" }]);
  });

  test("explains failed attachments by name", () => {
    expect(
      failedAttachmentMessage(
        [
          {
            kind: "workflow",
            source: "marketplace",
            id: "listing-1",
            reason: "unavailable",
          },
        ],
        [
          {
            kind: "workflow",
            source: "marketplace",
            id: "listing-1",
            name: "SEO Blog Writer",
          },
        ],
      ),
    ).toBe("SEO Blog Writer is no longer available");
  });

  test("separates multiple failed attachments into sentences", () => {
    expect(
      failedAttachmentMessage(
        [
          {
            kind: "workflow",
            source: "marketplace",
            id: "listing-1",
            reason: "unavailable",
          },
          {
            kind: "skill",
            source: "library",
            id: "seo-audit",
            reason: "installation_failed",
          },
        ],
        [
          {
            kind: "workflow",
            source: "marketplace",
            id: "listing-1",
            name: "SEO Blog Writer",
          },
          {
            kind: "skill",
            source: "library",
            id: "seo-audit",
            name: "SEO audit",
          },
        ],
      ),
    ).toBe(
      "SEO Blog Writer is no longer available. SEO audit couldn't be installed",
    );
  });
});

function drafts(kind: AttachmentDraft["kind"], count: number) {
  return Array.from({ length: count }, (_, index) => ({
    kind,
    source: "library",
    id: `${kind}-${index + 1}`,
    name: `${kind} ${index + 1}`,
  })) as AttachmentDraft[];
}

describe("updateScope", () => {
  test("turns down a workflow that lands after a skill took the last place", () => {
    const current = {
      workflows: drafts("workflow", MAX_ATTACHMENTS - 1),
      skills: drafts("skill", 1),
    };

    const next = updateScope(current, "workflows", (list) => [
      ...list,
      ...drafts("workflow", MAX_ATTACHMENTS).slice(-1),
    ]);

    expect(next).toBe(current);
    expect(next.workflows).toHaveLength(MAX_ATTACHMENTS - 1);
  });

  test("takes an addition that still fits under the shared cap", () => {
    const current = {
      workflows: drafts("workflow", MAX_ATTACHMENTS - 2),
      skills: drafts("skill", 1),
    };

    const next = updateScope(current, "skills", (list) => [
      ...list,
      ...drafts("skill", 2).slice(-1),
    ]);

    expect(next.skills).toHaveLength(2);
    expect(next.workflows).toBe(current.workflows);
  });

  test("always lets one be removed, even from a full list", () => {
    const current = {
      workflows: drafts("workflow", MAX_ATTACHMENTS),
      skills: [],
    };

    const next = updateScope(current, "workflows", (list) => list.slice(1));

    expect(next.workflows).toHaveLength(MAX_ATTACHMENTS - 1);
  });
});
