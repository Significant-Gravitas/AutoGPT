import { getTeamScopedQueryKey } from "@/components/contextual/TeamPicker/helpers";
import {
  getGetV2ListPresetsQueryKey,
  type getV2ListPresetsResponse,
} from "@/app/api/__generated__/endpoints/presets/presets";
import {
  getGetV1ListExecutionSchedulesForAGraphQueryKey,
  type getV1ListExecutionSchedulesForAGraphResponse,
} from "@/app/api/__generated__/endpoints/schedules/schedules";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import { unpaginate } from "@/app/api/helpers";
import type { InfiniteData, QueryClient } from "@tanstack/react-query";
import { splitPresetInputs } from "./components/selected-views/SelectedTriggerView/helpers";

export const AGENT_LIBRARY_SECTION_PADDING_X = "px-4";

export type TriggerKind = "trigger-agent" | "webhook-trigger";

export type SelectedTriggerKind =
  | TriggerKind
  | "loading"
  | "error"
  | "not-found";

export function isNewAgentTaskDisabled(args: {
  sidebarLoading: boolean;
  sidebarHasError?: boolean;
  isTemplateLoading: boolean;
  activeTab: string;
}): boolean {
  return (
    (args.sidebarLoading && !args.sidebarHasError) ||
    (args.isTemplateLoading && args.activeTab === "templates")
  );
}

// Optional type-hint prefixes for `activeItem` values on the Triggers tab,
// so the right detail view can render without waiting for the item lists.
// Bare IDs (old links, other tabs) parse with a null hint and are resolved
// by list membership instead. IDs are UUIDs, so the prefixes can't collide.
const TRIGGER_KIND_PREFIX: Record<TriggerKind, string> = {
  "trigger-agent": "agent:",
  "webhook-trigger": "preset:",
};

export function parseActiveItemParam(activeItem: string | null): {
  activeItemId: string | null;
  triggerKindHint: TriggerKind | null;
} {
  const entries = Object.entries(TRIGGER_KIND_PREFIX) as [
    TriggerKind,
    string,
  ][];
  for (const [kind, prefix] of entries) {
    if (activeItem?.startsWith(prefix)) {
      return {
        activeItemId: activeItem.slice(prefix.length),
        triggerKindHint: kind,
      };
    }
  }
  return { activeItemId: activeItem, triggerKindHint: null };
}

export function activeItemParamFor(kind: TriggerKind, id: string): string {
  return `${TRIGGER_KIND_PREFIX[kind]}${id}`;
}

/**
 * Presets set up as a trigger show under "Triggers", also once their webhook is
 * gone; the rest are templates.
 */
export function isWebhookPreset(preset: LibraryAgentPreset): boolean {
  return !!preset.webhook_id || !!splitPresetInputs(preset.inputs).maskKey;
}

/**
 * Refetch the workflow's presets and return them, so that a delete acts on
 * what is left. The list is an infinite query whose key also holds its page
 * params, so it is read by the key's prefix.
 */
export async function refetchPresets(args: {
  queryClient: QueryClient;
  graphID: string;
  organizationId: string | null;
  teamId: string | null;
}) {
  const queryKey = getTeamScopedQueryKey(
    getGetV2ListPresetsQueryKey({ graph_id: args.graphID }),
    args.organizationId,
    args.teamId,
  );
  await args.queryClient.refetchQueries({ queryKey });
  return args.queryClient
    .getQueriesData<InfiniteData<getV2ListPresetsResponse>>({ queryKey })
    .flatMap(([, data]) => (data?.pages ? unpaginate(data, "presets") : []));
}

/**
 * Read the workflow's schedules again after a delete, so the selection is
 * handed on from a list without the deleted schedule: the sidebar opens the
 * first schedule listed when nothing is selected. A read that fails leaves the
 * list it had, so the deleted schedule is taken out of that one.
 */
export async function refetchSchedulesAfterDelete(args: {
  queryClient: QueryClient;
  graphID: string;
  organizationId: string | null;
  teamId: string | null;
  deletedScheduleID: string;
}) {
  const queryKey = getTeamScopedQueryKey(
    getGetV1ListExecutionSchedulesForAGraphQueryKey(args.graphID),
    args.organizationId,
    args.teamId,
  );
  await args.queryClient.refetchQueries({ queryKey });
  const list =
    args.queryClient.getQueryData<getV1ListExecutionSchedulesForAGraphResponse>(
      queryKey,
    );
  if (list?.status !== 200) return;
  if (!list.data.some(({ id }) => id === args.deletedScheduleID)) return;
  args.queryClient.setQueryData(queryKey, {
    ...list,
    data: list.data.filter(({ id }) => id !== args.deletedScheduleID),
  });
}

/**
 * Resolve what a selected Triggers-tab item actually is. An unknown ID must
 * never be assumed to be a preset: fetching a preset by a trigger-agent ID
 * (or a stale link) guarantees a 404 error screen. List membership is the
 * source of truth; the URL hint only short-circuits the loading state, so a
 * wrong or stale hint self-corrects once the lists load.
 */
export function deriveSelectedTriggerKind(args: {
  activeItemId: string | null;
  triggerKindHint: TriggerKind | null;
  triggerAgents: Pick<LibraryAgent, "id">[] | undefined;
  presets: LibraryAgentPreset[] | undefined;
  presetsComplete: boolean;
  listsResolved: boolean;
  anyListFailed: boolean;
}): SelectedTriggerKind | null {
  if (!args.activeItemId) return null;
  if (args.triggerAgents?.some((t) => t.id === args.activeItemId)) {
    return "trigger-agent";
  }
  if (
    args.presets?.some((p) => isWebhookPreset(p) && p.id === args.activeItemId)
  ) {
    return "webhook-trigger";
  }
  // Membership is only conclusive once both lists resolved successfully.
  if (!args.listsResolved) {
    if (args.triggerKindHint) return args.triggerKindHint;
    return args.anyListFailed ? "error" : "loading";
  }
  // If the fetched presets page is capped/incomplete, the ID could be a
  // preset beyond it — let the by-ID detail view resolve it (fails fast
  // into the not-found card if truly gone).
  if (!args.presetsComplete) return "webhook-trigger";
  return "not-found";
}

export function getErrorStatus(error: unknown): number | null {
  if (typeof error !== "object" || error === null || !("status" in error)) {
    return null;
  }
  const status = (error as { status?: unknown }).status;
  return typeof status === "number" ? status : null;
}

/** A 4xx won't heal on retry — fail fast instead of stalling ~7s in backoff. */
export function retryUnlessClientError(
  failureCount: number,
  error: unknown,
): boolean {
  const status = getErrorStatus(error);
  return (
    failureCount < 3 && !(status !== null && status >= 400 && status < 500)
  );
}
