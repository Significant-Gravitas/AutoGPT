import type { CopilotSkillInfo } from "@/app/api/__generated__/models/copilotSkillInfo";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { MarketplaceSkill } from "@/app/api/__generated__/models/marketplaceSkill";
import type { RaiseAttachment } from "@/app/api/__generated__/models/raiseAttachment";
import type { StoreAgent } from "@/app/api/__generated__/models/storeAgent";
import type { SetStateAction } from "react";

export const MAX_ATTACHMENTS = 20;
export const SEARCH_DEBOUNCE_MS = 300;
export const MAX_SEARCH_RESULTS = 8;

export type AttachmentScope = "workflows" | "skills";

export type AttachmentsByScope = Record<AttachmentScope, AttachmentDraft[]>;

// Workflows and skills share one cap, and adding either can wait on a
// request, so an addition is checked against both lists as they are when it
// lands, not as they were when its row was clicked.
export function updateScope(
  current: AttachmentsByScope,
  scope: AttachmentScope,
  update: SetStateAction<AttachmentDraft[]>,
): AttachmentsByScope {
  const next = typeof update === "function" ? update(current[scope]) : update;
  const other = scope === "workflows" ? current.skills : current.workflows;
  const isAdding = next.length > current[scope].length;
  if (isAdding && next.length + other.length > MAX_ATTACHMENTS) return current;
  return { ...current, [scope]: next };
}

export interface AttachmentDraft {
  kind: "workflow" | "skill";
  source: "marketplace" | "library";
  id: string;
  name: string;
  marketplaceKey?: string;
}

export interface SearchHit {
  key: string;
  name: string;
  subtitle: string;
  kind: "workflow" | "skill";
  source: "marketplace" | "library";
  id: string;
  creator?: string;
  slug?: string;
  description?: string;
}

export function scoreSearchHit(hit: SearchHit, query: string) {
  const needle = query.trim().toLowerCase();
  if (!needle) return 0;
  const name = hit.name.toLowerCase();
  if (name === needle) return 100;
  if (name.startsWith(needle)) return 80;
  if (name.includes(needle)) return 60;
  const description = hit.description?.toLowerCase() ?? "";
  if (description.includes(needle)) return 40;
  if (hit.subtitle.toLowerCase().includes(needle)) return 20;
  return 1;
}

export function limitSearchHits(hits: SearchHit[], query: string) {
  const ranked = query.trim()
    ? [...hits].sort(
        (left, right) =>
          scoreSearchHit(right, query) - scoreSearchHit(left, query),
      )
    : hits;
  return ranked.slice(0, MAX_SEARCH_RESULTS);
}

export function marketplaceKey(creator: string, slug: string) {
  return `${creator.toLowerCase()}/${slug}`;
}

export function combineSearchHits({
  query,
  storeAgents,
  libraryAgents,
  skills,
  marketplaceSkills,
  scope,
}: {
  query: string;
  storeAgents: StoreAgent[];
  libraryAgents: LibraryAgent[];
  skills: CopilotSkillInfo[];
  marketplaceSkills: MarketplaceSkill[];
  scope: AttachmentScope;
}): SearchHit[] {
  // Browsing with nothing typed, the marketplace alone can fill the list, so
  // putting it first would bury the user's own workflows and skills — the half
  // they are likeliest to be after. Interleaving keeps both visible. A typed
  // query is ranked instead, so order in equals order out there.
  if (scope === "workflows") {
    const libraryWorkflows = libraryAgents.map(
      (agent): SearchHit => ({
        key: `library:workflow:${agent.id}`,
        name: agent.name,
        subtitle: "Library workflow",
        kind: "workflow",
        source: "library",
        id: agent.id,
      }),
    );
    return limitSearchHits(
      interleave(libraryWorkflows, storeAgents.map(marketplaceWorkflowHit)),
      query,
    );
  }
  const needle = query.trim().toLowerCase();
  const libraryHits = skills
    .filter((skill) => skillMatches(skill, needle))
    .map(
      (skill): SearchHit => ({
        key: `library:skill:${skill.name.toLowerCase()}`,
        name: skill.name,
        subtitle: "Library skill",
        kind: "skill",
        source: "library",
        id: skill.name,
        description: skill.description,
      }),
    );
  return limitSearchHits(
    interleave(libraryHits, marketplaceSkills.map(marketplaceSkillHit)),
    query,
  );
}

function interleave(left: SearchHit[], right: SearchHit[]): SearchHit[] {
  const merged: SearchHit[] = [];
  for (let i = 0; i < Math.max(left.length, right.length); i++) {
    if (i < left.length) merged.push(left[i]);
    if (i < right.length) merged.push(right[i]);
  }
  return merged;
}

export function skillMatches(skill: CopilotSkillInfo, needle: string) {
  if (!needle) return true;
  return (
    skill.name.toLowerCase().includes(needle) ||
    skill.description.toLowerCase().includes(needle)
  );
}

export function isHitSelected(attachments: AttachmentDraft[], hit: SearchHit) {
  return attachments.some((attachment) => hitsMatch(attachment, hit));
}

export function hitsMatch(attachment: AttachmentDraft, hit: SearchHit) {
  if (attachment.kind !== hit.kind || attachment.source !== hit.source) {
    return false;
  }
  if (hit.source === "marketplace") {
    const listing =
      hit.creator && hit.slug ? marketplaceKey(hit.creator, hit.slug) : null;
    return (
      attachment.id === hit.id ||
      (Boolean(listing) && attachment.marketplaceKey === listing)
    );
  }
  if (hit.kind === "skill") {
    return attachment.id.toLowerCase() === hit.id.toLowerCase();
  }
  return attachment.id === hit.id;
}

export function attachmentKey(attachment: AttachmentDraft) {
  return `${attachment.source}:${attachment.kind}:${attachment.id}`;
}

export function toDraft(hit: SearchHit, id: string): AttachmentDraft {
  return {
    kind: hit.kind,
    source: hit.source,
    id,
    name: hit.name,
    marketplaceKey:
      hit.creator && hit.slug
        ? marketplaceKey(hit.creator, hit.slug)
        : undefined,
  };
}

export function toRaiseAttachments(
  drafts: AttachmentDraft[],
): RaiseAttachment[] {
  return drafts.map((draft) => ({
    kind: draft.kind,
    source: draft.source,
    id: draft.id,
  }));
}

export function failedAttachmentMessage(
  failures: { kind: string; source: string; id: string; reason: string }[],
  drafts: AttachmentDraft[],
) {
  return failures
    .map((failure) => {
      const name =
        drafts.find(
          (draft) =>
            draft.kind === failure.kind &&
            draft.source === failure.source &&
            draft.id === failure.id,
        )?.name ?? failure.id;
      const reason =
        failure.reason === "unavailable"
          ? "is no longer available"
          : "couldn't be installed";
      return `${name} ${reason}`;
    })
    .join(". ");
}

function marketplaceWorkflowHit(agent: StoreAgent): SearchHit {
  return {
    key: `marketplace:workflow:${agent.creator.toLowerCase()}/${agent.slug}`,
    name: agent.agent_name,
    subtitle: "Marketplace workflow",
    kind: "workflow",
    source: "marketplace",
    // Resolved to a store listing version id when the row is added.
    id: "",
    creator: agent.creator,
    slug: agent.slug,
  };
}

// A Hub skill listing is addressed by its slug, so nothing needs resolving.
function marketplaceSkillHit(skill: MarketplaceSkill): SearchHit {
  return {
    key: `marketplace:skill:${skill.slug}`,
    name: skill.title,
    subtitle: "Marketplace skill",
    kind: "skill",
    source: "marketplace",
    id: skill.slug,
    description: skill.description,
  };
}
