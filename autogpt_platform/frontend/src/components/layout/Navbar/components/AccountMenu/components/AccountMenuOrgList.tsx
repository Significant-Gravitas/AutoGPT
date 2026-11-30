"use client";
import { Text } from "@/components/atoms/Text/Text";

import Avatar, {
  AvatarFallback,
  AvatarImage,
} from "@/components/atoms/Avatar/Avatar";
import Link from "next/link";
import { useOrgTeamSwitcher } from "../../OrgTeamSwitcher/useOrgTeamSwitcher";
import {
  PlusSignIcon,
  Settings02Icon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useState } from "react";
import {
  CreateOrganizationDialog,
  useAccountMenuCreateOrg,
} from "./CreateOrganizationDialog";

export function AccountMenuOrgList() {
  const { orgs, teams, activeOrg, activeTeam, switchOrg, switchTeam } =
    useOrgTeamSwitcher();
  const openCreateOrgFromMenu = useAccountMenuCreateOrg();
  const [isCreateDialogOpen, setIsCreateDialogOpen] = useState(false);

  function handleCreateOrganization() {
    if (openCreateOrgFromMenu) {
      openCreateOrgFromMenu();
      return;
    }
    setIsCreateDialogOpen(true);
  }

  const createOrgButton = (
    <button
      type="button"
      className="flex w-full items-center gap-2 rounded-lg bg-surface-hover px-2 py-1.5 text-body text-foreground-body hover:bg-surface-active"
      onClick={handleCreateOrganization}
      data-testid="create-organization-button"
    >
      <span className="flex h-5 w-5 items-center justify-center">
        <Icon icon={PlusSignIcon} size={14} />
      </span>
      <span className="flex-1 truncate text-left">Create organization</span>
    </button>
  );

  const standaloneDialog = !openCreateOrgFromMenu && (
    <CreateOrganizationDialog
      open={isCreateDialogOpen}
      onOpenChange={setIsCreateDialogOpen}
    />
  );

  if (orgs.length === 0) {
    return (
      <div className="flex flex-col gap-2 p-2">
        <div className="px-2 py-1 text-body text-foreground-tertiary">
          No organizations yet
        </div>
        {createOrgButton}
        {standaloneDialog}
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2 p-2">
      <div className="flex flex-col gap-0.5">
        <span className="px-2 py-1 text-caption font-medium text-foreground-subtle uppercase">
          Organizations
        </span>
        {orgs.map((org) => (
          <button
            key={org.id}
            type="button"
            aria-current={org.id === activeOrg?.id ? "true" : undefined}
            className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-body text-foreground-body hover:bg-surface-hover"
            onClick={() => switchOrg(org.id)}
          >
            <Avatar className="h-5 w-5">
              <AvatarImage src={org.avatar_url ?? ""} alt="" />
              <AvatarFallback className="text-caption">
                {org.name.charAt(0)}
              </AvatarFallback>
            </Avatar>
            <span className="flex-1 truncate text-left">{org.name}</span>
            {org.is_personal && (
              <Text variant="small" leading="4" as="span" tone="subtle">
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

      {teams.length > 0 && (
        <>
          <div className="border-t border-separator" />
          <div className="flex flex-col gap-0.5">
            <span className="px-2 py-1 text-caption font-medium text-foreground-subtle uppercase">
              Teams
            </span>
            {teams.map((team) => (
              <button
                key={team.id}
                type="button"
                aria-current={team.id === activeTeam?.id ? "true" : undefined}
                className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-body text-foreground-body hover:bg-surface-hover"
                onClick={() => switchTeam(team.id)}
              >
                <span className="flex-1 truncate text-left">{team.name}</span>
                {team.joinPolicy === "PRIVATE" && (
                  <Text variant="small" leading="4" as="span" tone="subtle">
                    Private
                  </Text>
                )}
                {team.id === activeTeam?.id && (
                  <Icon icon={Tick02Icon} size={14} tone="success" />
                )}
              </button>
            ))}
            <Link
              href="/org/teams"
              className="flex items-center gap-2 rounded-lg px-2 py-1.5 text-body text-foreground-tertiary hover:bg-surface-hover"
            >
              <Icon icon={Settings02Icon} size={14} />
              <span>Manage teams</span>
            </Link>
          </div>
        </>
      )}
      {standaloneDialog}
    </div>
  );
}
