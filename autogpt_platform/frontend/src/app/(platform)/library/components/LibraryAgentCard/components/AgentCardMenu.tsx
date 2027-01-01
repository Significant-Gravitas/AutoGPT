"use client";

import { OffMenuItem } from "@/app/(platform)/components/PlanLine/OffMenuItem";
import {
  getGetV2ListLibraryAgentsQueryKey,
  useDeleteV2DeleteLibraryAgent,
  postV2ForkLibraryAgent,
} from "@/app/api/__generated__/endpoints/library/library";
import {
  usePostV2BulkMoveAgents,
  getGetV2ListLibraryFoldersQueryKey,
} from "@/app/api/__generated__/endpoints/folders/folders";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { isTeamOrgActive, useOrgTeamStore } from "@/services/org-team/store";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { MoveToFolderDialog } from "../../MoveToFolderDialog/MoveToFolderDialog";
import { MoreHorizontalIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { isInAPersonsLibrary } from "../helpers";
import { ShareAgentDialog } from "../../ShareAgentDialog/ShareAgentDialog";
import { canShareWithATeam } from "../../ShareAgentDialog/helpers";
import {
  getTenantRequestInit,
  setLastUsedTeam,
} from "@/components/contextual/TeamPicker/helpers";
import { getDoneMessage } from "@/components/contextual/TeamPicker/teamActions";
import { getWorkPlace } from "@/components/contextual/TeamPicker/workPlace";
import { getBuilderHref } from "@/services/org-team/builder";
import { DuplicateWorkflowDialog } from "./DuplicateWorkflowDialog";

interface AgentCardMenuProps {
  agent: LibraryAgent;
  /** On a team's own page, that team: a copy starts there. */
  pageTeamId?: string;
}

export function AgentCardMenu({ agent, pageTeamId }: AgentCardMenuProps) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const router = useRouter();
  const [showDeleteDialog, setShowDeleteDialog] = useState(false);
  const [showMoveDialog, setShowMoveDialog] = useState(false);
  const [showShareDialog, setShowShareDialog] = useState(false);
  const [isDeletingAgent, setIsDeletingAgent] = useState(false);
  const [showDuplicateDialog, setShowDuplicateDialog] = useState(false);
  const [isDuplicatingAgent, setIsDuplicatingAgent] = useState(false);
  const [isRemovingFromFolder, setIsRemovingFromFolder] = useState(false);

  // Sharing targets a team, so it only shows in a team organization.
  // Ownership/admin rights are enforced by the backend (surfaced as a toast).
  const canShare = useOrgTeamStore(canShareWithATeam);
  const { offReason } = useOrgWork(agent.organization_id ?? null);
  const showOrgSettings = useGetFlag(Flag.SHOW_ORG_SETTINGS);

  const tenantRequest = getTenantRequestInit(
    agent.organization_id ?? null,
    agent.team_id ?? null,
  );
  const { mutateAsync: deleteAgent } = useDeleteV2DeleteLibraryAgent({
    request: tenantRequest,
  });
  // Where there are teams to pick from, a copy is new work and its dialog asks
  // where it goes. Elsewhere it stays beside the workflow.
  const isInOpenCompany = useOrgTeamStore(
    (state) =>
      isTeamOrgActive(state) && state.activeOrgID === agent.organization_id,
  );
  const asksForTeam = showOrgSettings && isInOpenCompany;
  const { mutateAsync: bulkMoveAgents } = usePostV2BulkMoveAgents({
    mutation: {
      onSuccess: () => {
        queryClient.invalidateQueries({
          queryKey: getGetV2ListLibraryAgentsQueryKey(),
        });
        queryClient.invalidateQueries({
          queryKey: getGetV2ListLibraryFoldersQueryKey(),
        });
      },
    },
    request: tenantRequest,
  });

  // `request` names the place the copy goes to.
  async function handleDuplicateAgent(request: RequestInit) {
    if (!agent.id) return;

    setIsDuplicatingAgent(true);

    try {
      const result = await postV2ForkLibraryAgent(agent.id, request);

      if (result.status === 200) {
        await queryClient.refetchQueries({
          queryKey: getGetV2ListLibraryAgentsQueryKey(),
        });

        const place = asksForTeam ? getWorkPlace(result.data) : null;
        // As the other forms on a team's page do, but once it is used.
        if (place?.team && pageTeamId) {
          setLastUsedTeam(place.team.orgId, place.team.id);
        }
        toast({
          title: place
            ? getDoneMessage("Duplicated", place)
            : "Workflow duplicated",
          description: `${result.data.name} has been created.`,
        });
        setShowDuplicateDialog(false);
      }
    } catch (error: unknown) {
      toast({
        title: "Failed to duplicate workflow",
        description:
          error instanceof Error
            ? error.message
            : "An unexpected error occurred.",
        variant: "destructive",
      });
    } finally {
      setIsDuplicatingAgent(false);
    }
  }

  async function handleRemoveFromFolder() {
    if (!agent.id) return;

    setIsRemovingFromFolder(true);

    try {
      await bulkMoveAgents({
        data: {
          agent_ids: [agent.id],
          folder_id: null,
        },
      });

      toast({
        title: "Removed from folder",
        description: "Workflow has been moved back to your library.",
      });
    } catch (error: unknown) {
      toast({
        title: "Failed to remove from folder",
        description:
          error instanceof Error
            ? error.message
            : "An unexpected error occurred.",
        variant: "destructive",
      });
    } finally {
      setIsRemovingFromFolder(false);
    }
  }

  async function handleDeleteAgent() {
    if (!agent.id) return;

    setIsDeletingAgent(true);

    try {
      await deleteAgent({ libraryAgentId: agent.id });

      await queryClient.refetchQueries({
        queryKey: getGetV2ListLibraryAgentsQueryKey(),
      });

      toast({ title: "Workflow deleted" });
      setShowDeleteDialog(false);
      router.push("/library");
    } catch (error: unknown) {
      toast({
        title: "Failed to delete workflow",
        description:
          error instanceof Error
            ? error.message
            : "An unexpected error occurred.",
        variant: "destructive",
      });
    } finally {
      setIsDeletingAgent(false);
    }
  }

  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <button
            className="absolute top-1 right-2 rounded p-1.5 text-foreground-secondary transition-opacity hover:bg-surface-hover"
            onClick={(e) => e.stopPropagation()}
            aria-label="More actions"
          >
            <Icon icon={MoreHorizontalIcon} className="h-5 w-5" />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          {agent.can_access_graph && (
            <>
              <DropdownMenuItem asChild>
                <Link
                  href={getBuilderHref({
                    graphId: agent.graph_id,

                    organizationId: agent.organization_id ?? null,
                    teamId: agent.team_id ?? null,
                  })}
                  target="_blank"
                  className="flex items-center gap-2"
                  data-testid="library-agent-card-open-in-builder-link"
                  onClick={(e) => e.stopPropagation()}
                >
                  Edit workflow
                </Link>
              </DropdownMenuItem>
              <DropdownMenuSeparator />
            </>
          )}
          {offReason ? (
            <OffMenuItem label="Duplicate workflow" reason={offReason} />
          ) : (
            <DropdownMenuItem
              onClick={(e) => {
                e.stopPropagation();
                if (asksForTeam) setShowDuplicateDialog(true);
                else handleDuplicateAgent(tenantRequest);
              }}
              disabled={isDuplicatingAgent}
            >
              Duplicate workflow
            </DropdownMenuItem>
          )}
          {showOrgSettings && canShare && (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                onClick={(e) => {
                  e.stopPropagation();
                  setShowShareDialog(true);
                }}
                data-testid="library-agent-card-share"
              >
                Share with a team
              </DropdownMenuItem>
            </>
          )}
          {isInAPersonsLibrary(agent) && (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                onClick={(e) => {
                  e.stopPropagation();
                  setShowMoveDialog(true);
                }}
              >
                Move to folder
              </DropdownMenuItem>
            </>
          )}
          {agent.folder_id && (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                onClick={(e) => {
                  e.stopPropagation();
                  handleRemoveFromFolder();
                }}
                disabled={isRemovingFromFolder}
              >
                Remove from folder
              </DropdownMenuItem>
            </>
          )}
          {agent.can_delete !== false && (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                onClick={(e) => {
                  e.stopPropagation();
                  setShowDeleteDialog(true);
                }}
                tone="error-strong"
              >
                Delete workflow
              </DropdownMenuItem>
            </>
          )}
        </DropdownMenuContent>
      </DropdownMenu>

      <Dialog
        controlled={{
          isOpen: showDeleteDialog,
          set: setShowDeleteDialog,
        }}
        styling={{ maxWidth: "32rem" }}
        title="Delete workflow"
      >
        <Dialog.Content>
          <div>
            <Text variant="large">
              Are you sure you want to delete this workflow? This action cannot
              be undone.
            </Text>
            <Dialog.Footer>
              <Button
                variant="secondary"
                disabled={isDeletingAgent}
                onClick={() => setShowDeleteDialog(false)}
              >
                Cancel
              </Button>
              <Button
                variant="destructive"
                onClick={handleDeleteAgent}
                loading={isDeletingAgent}
              >
                Delete Workflow
              </Button>
            </Dialog.Footer>
          </div>
        </Dialog.Content>
      </Dialog>

      <DuplicateWorkflowDialog
        workflowName={agent.name}
        startTeamId={pageTeamId}
        isOpen={showDuplicateDialog}
        setIsOpen={setShowDuplicateDialog}
        isDuplicating={isDuplicatingAgent}
        onDuplicate={handleDuplicateAgent}
      />

      <MoveToFolderDialog
        agentId={agent.id}
        agentName={agent.name}
        currentFolderId={agent.folder_id}
        organizationId={agent.organization_id ?? null}
        teamId={agent.team_id ?? null}
        isOpen={showMoveDialog}
        setIsOpen={setShowMoveDialog}
      />

      {canShare && (
        <ShareAgentDialog
          agent={agent}
          isOpen={showShareDialog}
          setIsOpen={setShowShareDialog}
        />
      )}
    </>
  );
}
