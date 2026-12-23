import {
  getGetV2GetLibraryAgentQueryKey,
  getGetV2ListTriggerAgentsQueryKey,
  useGetV2GetLibraryAgent,
  useGetV2ListTriggerAgents,
} from "@/app/api/__generated__/endpoints/library/library";
import {
  getGetV2GetASpecificPresetQueryKey,
  useGetV2GetASpecificPreset,
} from "@/app/api/__generated__/endpoints/presets/presets";
import {
  getGetV1ListExecutionSchedulesForAGraphQueryKey,
  useGetV1ListExecutionSchedulesForAGraph,
} from "@/app/api/__generated__/endpoints/schedules/schedules";
import { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import { okData } from "@/app/api/helpers";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { useStableCallback } from "@/hooks/useStableCallback";
import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import { isWorkspaceOpen, useOrgTeamStore } from "@/services/org-team/store";
import { useSchedulerOutage } from "@/services/schedules/useSchedulerOutage";
import { useSchedulerRetryOptions } from "@/services/schedules/useSchedulerQueryOptions";
import { useParams } from "next/navigation";
import { useSearchParams } from "next/navigation";
import { parseAsString, useQueryStates } from "nuqs";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  activeItemParamFor,
  deriveSelectedTriggerKind,
  parseActiveItemParam,
  retryUnlessClientError,
  SelectedTriggerKind,
} from "./helpers";
import { useAgentPresetsQuery } from "./hooks/useAgentPresetsQuery";
import { decodeBuilderTenantScope } from "@/services/org-team/builder";
import { useDropGoneSchedule } from "./hooks/useDropGoneSchedule";

function parseTab(
  value: string | null,
): "runs" | "scheduled" | "templates" | "triggers" {
  if (
    value === "runs" ||
    value === "scheduled" ||
    value === "templates" ||
    value === "triggers"
  ) {
    return value;
  }
  return "runs";
}

export function useNewAgentLibraryView() {
  const { id } = useParams();
  const agentId = id as string;
  const searchParams = useSearchParams();
  const activeOrgID = useOrgTeamStore((s) => s.activeOrgID);
  const activeTeamID = useOrgTeamStore((s) => s.activeTeamID);
  const isOrgTeamLoaded = useOrgTeamStore(isWorkspaceOpen);
  const explicitScope = decodeBuilderTenantScope(
    searchParams.get("organizationId"),
    searchParams.get("teamId"),
  );
  const requestedOrgID = explicitScope
    ? explicitScope.organizationId
    : activeOrgID;
  const requestedTeamID = explicitScope ? explicitScope.teamId : activeTeamID;

  // TODO(#12740 / autogpt-pr-reviewer): when agent.is_hidden is true,
  // surface a banner that this is a trigger agent and link to its parent.
  // Needs a back-derivation path (parent has no FK to its triggers) —
  // either a new endpoint or scanning AgentExecutorBlock constantInput
  // across the user's library.
  const {
    data: agent,
    isSuccess,
    error,
  } = useGetV2GetLibraryAgent(agentId, {
    request: getTenantRequestInit(
      requestedOrgID,
      requestedTeamID,
      isOrgTeamLoaded,
    ),
    query: {
      queryKey: getTeamScopedQueryKey(
        getGetV2GetLibraryAgentQueryKey(agentId),
        requestedOrgID,
        requestedTeamID,
      ),
      enabled: isOrgTeamLoaded,
      select: okData,
      // A workflow that isn't there, or isn't the person's, is refused at
      // once rather than after the retries' backoff.
      retry: retryUnlessClientError,
    },
  });

  const agentOrgID = agent?.organization_id ?? requestedOrgID;
  const agentTeamID = agent?.team_id ?? requestedTeamID;

  const { enabled: triggerAgentsEnabled, ready: triggerAgentsFlagReady } =
    useFlagStatus(Flag.GENERIC_TRIGGER_AGENTS);
  // This list is unpaginated on the backend, so membership is authoritative.
  const triggerAgentsQuery = useGetV2ListTriggerAgents(agentId, {
    request: getTenantRequestInit(agentOrgID, agentTeamID),
    query: {
      queryKey: getTeamScopedQueryKey(
        getGetV2ListTriggerAgentsQueryKey(agentId),
        agentOrgID,
        agentTeamID,
      ),
      enabled: triggerAgentsEnabled && !!agent,
      select: okData,
      retry: retryUnlessClientError,
    },
  });
  const triggerAgents = triggerAgentsQuery.data;

  const presetsQuery = useAgentPresetsQuery(
    agent?.graph_id,
    agentOrgID,
    agentTeamID,
  );
  const presets = presetsQuery.presets;
  const presetsComplete = presetsQuery.presetsComplete;

  const [{ activeItem, activeTab: activeTabRaw }, setQueryStates] =
    useQueryStates({
      activeItem: parseAsString,
      activeTab: parseAsString,
    });

  const activeTab = useMemo(() => parseTab(activeTabRaw), [activeTabRaw]);
  const { activeItemId, triggerKindHint } = parseActiveItemParam(activeItem);

  const onTemplatesTab = Boolean(activeTab === "templates" && activeItemId);
  const templateQuery = useGetV2GetASpecificPreset(activeItemId ?? "", {
    request: getTenantRequestInit(agentOrgID, agentTeamID),
    query: {
      queryKey: getTeamScopedQueryKey(
        getGetV2GetASpecificPresetQueryKey(activeItemId ?? ""),
        agentOrgID,
        agentTeamID,
      ),
      enabled: onTemplatesTab && !!agent,
      select: okData,
      retry: retryUnlessClientError,
    },
  });
  // This query shares its cache key with SelectedTriggerView's preset detail
  // fetch, so its state must stay scoped to the Templates tab — a preset 404
  // on the Triggers tab is handled inline there, not as a page-level error.
  const activeTemplate =
    onTemplatesTab && templateQuery.data?.id === activeItemId
      ? templateQuery.data
      : null;
  const isTemplateLoading = templateQuery.isLoading;
  const templateError = onTemplatesTab ? templateQuery.error : null;

  useEffect(() => {
    if (!activeTabRaw && !activeItem) {
      setQueryStates({
        activeTab: "runs",
      });
    }
  }, [activeTabRaw, activeItem, setQueryStates]);

  const [sidebarCounts, setSidebarCounts] = useState({
    runsCount: 0,
    schedulesCount: 0,
    templatesCount: 0,
    triggersCount: 0,
  });

  const [sidebarLoading, setSidebarLoading] = useState(true);
  const [sidebarHasError, setSidebarHasError] = useState(false);

  const hasAnyItems = useMemo(
    () =>
      (sidebarCounts.runsCount ?? 0) > 0 ||
      (sidebarCounts.schedulesCount ?? 0) > 0 ||
      (sidebarCounts.templatesCount ?? 0) > 0 ||
      (sidebarCounts.triggersCount ?? 0) > 0,
    [sidebarCounts],
  );

  // Show sidebar layout while loading or when there are items or settings is selected
  const showSidebarLayout =
    sidebarLoading || hasAnyItems || activeItem === "settings";

  // Leave the Triggers tab when it becomes empty — but never while an item
  // is still selected: a stale selection must keep its detail pane (showing
  // the not-found state) instead of being re-routed to Runs as a bogus run ID.
  useEffect(() => {
    if (
      activeTab === "triggers" &&
      !activeItemId &&
      sidebarCounts.triggersCount === 0 &&
      !sidebarLoading
    ) {
      setQueryStates({
        activeTab: "runs",
      });
    }
  }, [
    activeTab,
    activeItemId,
    sidebarCounts.triggersCount,
    sidebarLoading,
    setQueryStates,
  ]);

  function handleSelectRun(
    id: string,
    tab?: "runs" | "scheduled" | "templates" | "triggers",
  ) {
    setQueryStates({
      activeItem: id,
      activeTab: tab ?? "runs",
    });
  }

  function handleClearSelectedRun() {
    setQueryStates({
      activeItem: null,
    });
  }

  // A trigger's selection carries a kind prefix, so compare the parsed ID.
  // Stable, so a delete that finishes after the selection changed checks the
  // current selection, not the one from when it started.
  const handleItemDeleted = useStableCallback((deletedID: string) => {
    if (activeItemId === deletedID) handleClearSelectedRun();
  });

  const schedulerRetryOptions = useSchedulerRetryOptions();
  const schedulesQuery = useGetV1ListExecutionSchedulesForAGraph(
    agent?.graph_id || "",
    {
      request: getTenantRequestInit(agentOrgID, agentTeamID),
      query: {
        queryKey: getTeamScopedQueryKey(
          getGetV1ListExecutionSchedulesForAGraphQueryKey(
            agent?.graph_id || "",
          ),
          agentOrgID,
          agentTeamID,
        ),
        enabled: !!agent?.graph_id,
        select: okData,
        ...schedulerRetryOptions,
      },
    },
  );
  const schedules = schedulesQuery.data;
  // Unknown, not none: a workflow with schedules but no runs yet isn't empty.
  const schedulesUnavailable = useSchedulerOutage(schedulesQuery);

  useDropGoneSchedule({
    scheduleID: activeTab === "scheduled" ? activeItemId : null,
    schedules,
    // A read in flight, such as the one a schedule's creation starts, may
    // hold the schedule: wait for it rather than read the list again.
    listSettled: schedulesQuery.isSuccess && !schedulesQuery.isFetching,
    listReadAt: schedulesQuery.dataUpdatedAt,
    readList: schedulesQuery.refetch,
    onGone: handleClearSelectedRun,
  });

  function handleSetActiveTab(
    tab: "runs" | "scheduled" | "templates" | "triggers",
  ) {
    setQueryStates({
      activeTab: tab,
    });
  }

  function handleSelectSettings() {
    setQueryStates({
      activeItem: "settings",
      activeTab: "runs", // Reset to runs tab when going to settings
    });
  }

  const handleCountsChange = useCallback(
    (counts: {
      runsCount: number;
      schedulesCount: number;
      templatesCount: number;
      triggersCount: number;
      loading?: boolean;
      hasError?: boolean;
    }) => {
      setSidebarCounts({
        runsCount: counts.runsCount,
        schedulesCount: counts.schedulesCount,
        templatesCount: counts.templatesCount,
        triggersCount: counts.triggersCount,
      });
      if (counts.loading !== undefined) {
        setSidebarLoading(counts.loading);
      }
      if (counts.hasError !== undefined) {
        setSidebarHasError(counts.hasError);
      }
    },
    [],
  );

  function onItemCreated(
    createEvent:
      | { type: "runs"; item: GraphExecutionMeta }
      | { type: "triggers"; item: LibraryAgentPreset }
      | { type: "scheduled"; item: GraphExecutionJobInfo },
  ) {
    handleSelectRun(
      createEvent.type === "triggers"
        ? activeItemParamFor("webhook-trigger", createEvent.item.id)
        : createEvent.item.id,
      createEvent.type,
    );
  }

  function onRunInitiated(newRun: GraphExecutionMeta) {
    if (!agent) return;
    onItemCreated({ item: newRun, type: "runs" });
  }

  function onTriggerSetup(newTrigger: LibraryAgentPreset) {
    if (!agent) return;
    onItemCreated({ item: newTrigger, type: "triggers" });
  }

  function onScheduleCreated(newSchedule: GraphExecutionJobInfo) {
    if (!agent) return;
    onItemCreated({ item: newSchedule, type: "scheduled" });
  }

  const triggerAgentsUnresolved =
    !triggerAgentsFlagReady ||
    (triggerAgentsEnabled && !triggerAgentsQuery.isSuccess);
  const selectedTriggerKind: SelectedTriggerKind | null =
    activeTab === "triggers"
      ? deriveSelectedTriggerKind({
          activeItemId,
          triggerKindHint,
          triggerAgents,
          presets,
          presetsComplete,
          listsResolved:
            presetsQuery.presetsSettled && !triggerAgentsUnresolved,
          anyListFailed: presetsQuery.isError || triggerAgentsQuery.isError,
        })
      : null;
  function retryTriggerLists() {
    if (presetsQuery.isError) presetsQuery.refetch();
    if (triggerAgentsQuery.isError) triggerAgentsQuery.refetch();
  }

  return {
    agentId: id,
    agent,
    ready: isSuccess,
    activeTemplate,
    isTemplateLoading,
    error: error || templateError,
    // The sidebar reports its counts after it renders; the page's own read
    // already has the schedules, so a schedule-only workflow that comes back
    // from an outage never drops to the first-run screen meanwhile.
    hasAnyItems: hasAnyItems || (schedules?.length ?? 0) > 0,
    schedulesUnavailable,
    showSidebarLayout,
    activeItemId,
    selectedTriggerKind,
    retryTriggerLists,
    sidebarLoading,
    activeTab,
    sidebarHasError,
    setActiveTab: handleSetActiveTab,
    handleClearSelectedRun,
    handleItemDeleted,
    handleCountsChange,
    handleSelectRun,
    handleSelectSettings,
    onRunInitiated,
    onTriggerSetup,
    onScheduleCreated,
  };
}
