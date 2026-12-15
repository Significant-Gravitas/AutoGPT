"use client";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import {
  ArrowDown01Icon,
  MoreHorizontalIcon,
  PlusSignIcon,
} from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";
import NextLink from "next/link";

import { SHOW_DELETE_TEAM } from "./helpers";
import { CreateTeamDialog } from "./components/CreateTeamDialog/CreateTeamDialog";
import { TeamManagePanel } from "./components/TeamManagePanel/TeamManagePanel";
import { TeamMembersPreview } from "./components/TeamMembersPreview/TeamMembersPreview";
import { useTeamsSection } from "./useTeamsSection";

interface Props {
  orgId: string;
  orgMembers: OrgMemberResponse[];
  currentMember: OrgMemberResponse | null;
}

export function TeamsSection({ orgId, orgMembers, currentMember }: Props) {
  const {
    teams,
    isLoading,
    expandedTeamId,
    setExpandedTeamId,
    openMemberTeamIds,
    toggleMembers,
    teamToDelete,
    setTeamToDelete,
    isDeleting,
    handleJoin,
    handleDeleteConfirmed,
    isCreateOpen,
    setIsCreateOpen,
    refreshTeams,
  } = useTeamsSection({ orgId });

  const orgIsAdmin = Boolean(
    currentMember?.is_owner || currentMember?.is_admin,
  );
  const canCreate = orgIsAdmin;
  const canDelete = SHOW_DELETE_TEAM && orgIsAdmin;

  return (
    <section className="flex flex-col gap-4" data-testid="org-teams-section">
      <div className="flex items-center justify-between">
        <div className="flex items-baseline gap-3">
          <Text variant="h4" as="h2">
            Teams ({teams.length})
          </Text>
          <Link href="/teams" variant="secondary">
            All teams
          </Link>
        </div>
        {canCreate ? (
          <Button
            variant="secondary"
            size="small"
            onClick={() => setIsCreateOpen(true)}
            data-testid="create-team-button"
          >
            <Icon icon={PlusSignIcon} size={14} />
            New team
          </Button>
        ) : null}
      </div>

      {isLoading ? (
        <Text variant="small" className="text-foreground-tertiary">
          Loading teams…
        </Text>
      ) : teams.length === 0 ? (
        <Text variant="small" className="text-foreground-tertiary">
          This organization has no teams yet.
        </Text>
      ) : (
        <ul className="flex flex-col divide-y divide-separator">
          {teams.map((team) => {
            const isExpanded = expandedTeamId === team.id;
            const isMembersOpen = openMemberTeamIds.has(team.id);
            return (
              <li
                key={team.id}
                className="flex flex-col gap-3 py-3"
                data-testid="org-team-row"
              >
                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    onClick={() => toggleMembers(team.id)}
                    aria-expanded={isMembersOpen}
                    aria-controls={`team-members-${team.id}`}
                    className="flex min-w-0 flex-1 items-center gap-2 rounded text-left transition-colors hover:opacity-80"
                    data-testid="team-expand-button"
                  >
                    <Icon
                      icon={ArrowDown01Icon}
                      className={cn(
                        "h-4 w-4 shrink-0 text-foreground-tertiary transition-transform duration-200",
                        isMembersOpen && "rotate-180",
                      )}
                    />
                    <span className="flex min-w-0 flex-col">
                      <span className="truncate text-body font-medium">
                        {team.name}
                      </span>
                      <span className="text-caption text-foreground-tertiary">
                        {team.member_count}{" "}
                        {team.member_count === 1 ? "member" : "members"}
                      </span>
                    </span>
                  </button>
                  {team.is_default ? (
                    <Badge variant="info">Default</Badge>
                  ) : team.join_policy !== "OPEN" ? (
                    <Badge variant="info">Private</Badge>
                  ) : null}
                  <DropdownMenu>
                    <DropdownMenuTrigger asChild>
                      <button
                        className="rounded p-1.5 text-foreground-secondary transition-colors hover:bg-surface-hover"
                        aria-label={`Team actions for ${team.name}`}
                        data-testid="team-actions-button"
                      >
                        <Icon icon={MoreHorizontalIcon} className="h-5 w-5" />
                      </button>
                    </DropdownMenuTrigger>
                    <DropdownMenuContent align="end">
                      {team.is_member ? (
                        <DropdownMenuItem asChild data-testid="team-open-item">
                          <NextLink
                            href={`/teams/${encodeURIComponent(team.id)}`}
                          >
                            Open
                          </NextLink>
                        </DropdownMenuItem>
                      ) : null}
                      {!team.is_default &&
                      team.join_policy === "OPEN" &&
                      !team.is_member ? (
                        <DropdownMenuItem
                          onClick={() => handleJoin(team)}
                          data-testid="team-join-item"
                        >
                          Join
                        </DropdownMenuItem>
                      ) : null}
                      <DropdownMenuItem
                        onClick={() => setExpandedTeamId(team.id)}
                        data-testid="manage-team-button"
                      >
                        Manage
                      </DropdownMenuItem>
                      {canDelete && !team.is_default ? (
                        <DropdownMenuItem
                          onClick={() => setTeamToDelete(team)}
                          className="text-error-foreground focus:bg-error-surface focus:text-error-foreground"
                          data-testid="team-delete-item"
                        >
                          Delete
                        </DropdownMenuItem>
                      ) : null}
                    </DropdownMenuContent>
                  </DropdownMenu>
                </div>

                {isMembersOpen ? (
                  <TeamMembersPreview
                    orgId={orgId}
                    team={team}
                    orgIsAdmin={orgIsAdmin}
                    onChanged={refreshTeams}
                  />
                ) : null}

                {isExpanded ? (
                  <TeamManagePanel
                    orgId={orgId}
                    team={team}
                    orgMembers={orgMembers}
                    currentUserId={currentMember?.user_id}
                    orgIsAdmin={orgIsAdmin}
                    onChanged={refreshTeams}
                    onDone={() => setExpandedTeamId(null)}
                    onLeft={() => {
                      setExpandedTeamId(null);
                      void refreshTeams();
                    }}
                  />
                ) : null}
              </li>
            );
          })}
        </ul>
      )}

      <CreateTeamDialog
        orgId={orgId}
        open={isCreateOpen}
        onOpenChange={setIsCreateOpen}
        onCreated={refreshTeams}
      />

      <Dialog
        title="Delete team"
        styling={{ maxWidth: "26rem" }}
        controlled={{
          isOpen: Boolean(teamToDelete),
          set: (open) => {
            if (!open && !isDeleting) setTeamToDelete(null);
          },
        }}
      >
        <Dialog.Content>
          <Text variant="body">
            Delete {teamToDelete?.name}? The team will disappear from active
            workspaces and its members will lose team access. Its resources and
            history stay preserved, and members remain in the organization.
          </Text>
          <div className="flex justify-end gap-2 pt-4">
            <Button
              variant="secondary"
              onClick={() => setTeamToDelete(null)}
              disabled={isDeleting}
            >
              Cancel
            </Button>
            <Button
              variant="destructive"
              loading={isDeleting}
              onClick={handleDeleteConfirmed}
            >
              Delete team
            </Button>
          </div>
        </Dialog.Content>
      </Dialog>
    </section>
  );
}
