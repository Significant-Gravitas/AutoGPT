"use client";

import Avatar, {
  AvatarFallback,
  AvatarImage,
} from "@/components/atoms/Avatar/Avatar";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { CreateOrgDialog } from "@/components/contextual/CreateOrgDialog/CreateOrgDialog";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { isProtectedOrgAvatarUrl } from "@/services/org-team/avatar";
import { useCanCreateOrganization } from "@/services/org-team/useCanCreateOrganization";
import { PlusSignIcon, Tick02Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";
import { useOrgTeamSwitcher } from "../../OrgTeamSwitcher/useOrgTeamSwitcher";

interface Props {
  onSelect?: () => void;
}

export function AccountMenuOrgList({ onSelect }: Props) {
  const [isCreateOpen, setIsCreateOpen] = useState(false);
  const canManageOrgs = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  // Access inherited through someone else's organization lets the account
  // switch organizations, not create one: the backend would refuse it.
  const canCreateOrganization = useCanCreateOrganization({
    enabled: canManageOrgs === true,
  });
  const { orgs, activeOrg, switchOrg, isLoaded } = useOrgTeamSwitcher();

  function handleSwitchOrg(orgId: string) {
    switchOrg(orgId);
    onSelect?.();
  }

  if (!canManageOrgs || !isLoaded) {
    return null;
  }

  const createOrgButton = canCreateOrganization ? (
    <button
      type="button"
      className="flex w-full items-center gap-2 rounded-lg bg-surface-hover px-2 py-1.5 text-body text-foreground-body hover:bg-surface-active"
      onClick={() => setIsCreateOpen(true)}
      data-testid="create-organization-button"
    >
      <span className="flex h-5 w-5 items-center justify-center">
        <Icon icon={PlusSignIcon} size={14} />
      </span>
      <span className="flex-1 truncate text-left">Create organization</span>
    </button>
  ) : null;

  const createOrgDialog = canCreateOrganization ? (
    <CreateOrgDialog open={isCreateOpen} onOpenChange={setIsCreateOpen} />
  ) : null;

  if (orgs.length === 0) {
    return (
      <>
        <div className="flex flex-col gap-2 p-2">
          <div className="px-2 py-1 text-body text-foreground-tertiary">
            No organizations yet
          </div>
          {createOrgButton}
        </div>
        {createOrgDialog}
      </>
    );
  }

  return (
    <>
      <div className="flex flex-col gap-2 p-2">
        <div className="flex flex-col gap-0.5">
          <span className="px-2 py-1 text-caption font-medium text-foreground-subtle uppercase">
            Organizations
          </span>
          {orgs.map((org) => (
            <button
              key={org.id}
              type="button"
              data-org-id={org.id}
              className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-body text-foreground-body hover:bg-surface-hover"
              aria-current={org.id === activeOrg?.id ? "true" : undefined}
              onClick={() => handleSwitchOrg(org.id)}
            >
              <Avatar className="h-5 w-5">
                <AvatarImage
                  src={org.avatarUrl ?? ""}
                  alt=""
                  unoptimized={isProtectedOrgAvatarUrl(org.avatarUrl)}
                />
                <AvatarFallback className="text-caption">
                  {org.name.charAt(0)}
                </AvatarFallback>
              </Avatar>
              <span className="flex-1 truncate text-left">{org.name}</span>
              {org.isPersonal && (
                <Text variant="small" leading="tight" as="span" tone="subtle">
                  Personal
                </Text>
              )}
              {org.id === activeOrg?.id && (
                <Icon icon={Tick02Icon} size={14} tone="success" />
              )}
            </button>
          ))}
          {createOrgButton}
        </div>
      </div>
      {createOrgDialog}
    </>
  );
}
