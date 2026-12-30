"use client";

import {
  getGetWorkspaceStorageUsageQueryKey,
  useGetWorkspaceStorageUsage,
} from "@/app/api/__generated__/endpoints/workspace/workspace";
import { Progress } from "@/components/atoms/Progress/Progress";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { formatFileSize } from "../ArtifactsList/helpers";
import { useExpertsLabels } from "@/services/experts/experts-label";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { isWorkspaceOpen, useOrgTeamStore } from "@/services/org-team/store";

export function StorageUsage() {
  const words = useExpertsLabels();
  const activeOrgID = useOrgTeamStore((s) => s.activeOrgID);
  const activeTeamID = useOrgTeamStore((s) => s.activeTeamID);
  const isTenantReady = useOrgTeamStore(isWorkspaceOpen);
  const { data, isLoading, isError } = useGetWorkspaceStorageUsage({
    query: {
      enabled: isTenantReady,
      queryKey: getTeamScopedQueryKey(
        getGetWorkspaceStorageUsageQueryKey(),
        activeOrgID,
        activeTeamID,
      ),
      select: (res) => (res.status === 200 ? res.data : null),
    },
    request: getTenantRequestInit(activeOrgID, activeTeamID, isTenantReady),
  });

  // Until the workspace loads the query waits, which it reports as not
  // loading; that wait is loading too.
  if (isLoading || !isTenantReady) {
    return (
      <div
        className="flex items-center gap-3"
        data-testid="storage-usage-loading"
      >
        <Skeleton className="h-1.5 w-32 rounded-pill" />
        <Skeleton className="h-3 w-28" />
      </div>
    );
  }

  if (isError || !data) return null;

  const percent = Math.min(Math.max(data.used_percent, 0), 100);
  const usedLabel = `${Math.round(percent)}% of storage used`;
  const internalBytes = data.internal_bytes ?? 0;

  return (
    <div
      className="flex items-center gap-3"
      title={usedLabel}
      data-testid="storage-usage"
    >
      <Text variant="small" as="span" tone="secondary">
        Storage
      </Text>
      <Progress
        value={percent}
        role="progressbar"
        aria-valuenow={percent}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-label={usedLabel}
        track="subtle"
        tone={percent > 95 ? "error" : "muted"}
        className="h-1.5 w-32"
      />
      <Text variant="small" as="span" tone="secondary">
        <span className="font-medium text-foreground-body">
          {formatFileSize(data.used_bytes)}
        </span>{" "}
        of {formatFileSize(data.limit_bytes)}
      </Text>
      {internalBytes > 0 ? (
        <Text
          variant="small"
          as="span"
          tone="secondary"
          className="hidden lg:inline"
        >
          {words.filesInternal(formatFileSize(internalBytes))}
        </Text>
      ) : null}
    </div>
  );
}
