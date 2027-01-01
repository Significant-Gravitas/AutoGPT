"use client";

import { WorkflowSquare10Icon } from "@hugeicons/core-free-icons";

import { useTeamRights } from "@/app/(platform)/teams/useTeamRights";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { useOrgTeamStore } from "@/services/org-team/store";

/** The Company-wide tab while the organization has no workflow of its own. */
export function CompanyWideEmpty() {
  const orgID = useOrgTeamStore((state) => state.activeOrgID) ?? "";
  const orgName = useOrgTeamStore(
    (state) => state.orgs.find((org) => org.id === orgID)?.name ?? "",
  );
  const { isOrgAdmin, isLoading } = useTeamRights(orgID);

  return (
    <div className="flex min-h-[200px] flex-col items-center justify-center gap-2 text-center">
      <Icon icon={WorkflowSquare10Icon} size={40} tone="muted" />
      {isLoading ? null : (
        <Text variant="body" tone="muted" className="max-w-md text-balance">
          Nothing company-wide yet.{" "}
          {isOrgAdmin
            ? `Save a workflow to "${orgName} · Company-wide" and everyone here can run and change it.`
            : `Workflows that belong to all of ${orgName}, not to one team, show here.`}
        </Text>
      )}
    </div>
  );
}
