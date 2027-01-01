"use client";

import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import {
  deleteV2DeleteLibraryAgent,
  getGetV2ListLibraryAgentsQueryKey,
  postV2AddMarketplaceAgent,
  useGetV2ListLibraryAgents,
} from "@/app/api/__generated__/endpoints/library/library";
import { getV2GetSpecificAgent } from "@/app/api/__generated__/endpoints/store/store";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { LibraryAgentResponse } from "@/app/api/__generated__/models/libraryAgentResponse";
import { Button } from "@/components/atoms/Button/Button";
import type { ButtonProps } from "@/components/atoms/Button/helpers";
import { Text } from "@/components/atoms/Text/Text";
import { SplitButton } from "@/components/atoms/SplitButton/SplitButton";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { sortTeams } from "@/services/org-team/team-order";
import {
  getAddedLine,
  getAddedMessage,
} from "@/components/contextual/TeamPicker/teamActions";
import { TeamMenu } from "@/components/contextual/TeamPicker/TeamMenu";
import {
  findWorkPlace,
  getWorkPlace,
} from "@/components/contextual/TeamPicker/workPlace";
import { TeamsNotLoaded } from "@/components/contextual/TeamPicker/TeamsNotLoaded";
import { useCanAddCompanyWide } from "@/components/contextual/TeamPicker/useCanAddCompanyWide";
import { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { isTeamOrgActive, useOrgTeamStore } from "@/services/org-team/store";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { getLibraryAgentHref } from "@/services/org-team/builder";
import * as Sentry from "@sentry/nextjs";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState, type SyntheticEvent } from "react";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

function UndoActions({
  libraryAgentID,
  libraryHref,
  onUndo,
}: {
  libraryAgentID: string;
  libraryHref: string;
  onUndo: (id: string) => Promise<void>;
}) {
  const [isUndoing, setIsUndoing] = useState(false);

  return (
    <div className="mt-6 flex items-center gap-2">
      <Button
        variant="primary"
        size="small"
        as="NextLink"
        tone="primary"
        // oxlint-disable-next-line design-system/no-restyle -- a light button on the dark toast; no Button variant is light-on-dark
        className="bg-surface-active hover:bg-border-strong hover:text-foreground-emphasis"
        href={libraryHref}
      >
        Open workflow
      </Button>
      <Button
        variant="ghost"
        size="small"
        loading={isUndoing}
        // oxlint-disable-next-line design-system/no-restyle, design-system/no-misused-role -- a quiet text button on the dark toast; no Button variant is light-on-dark, and no text role has surface-active's #DADADC
        className="border-none text-surface-active hover:bg-transparent hover:text-foreground-subtle"
        onClick={async () => {
          setIsUndoing(true);
          try {
            await onUndo(libraryAgentID);
          } finally {
            setIsUndoing(false);
          }
        }}
      >
        {isUndoing ? "Undoing..." : "Undo"}
      </Button>
    </div>
  );
}

// The card behind the button opens on a click, Enter or Space.
function stopPropagation(event: SyntheticEvent) {
  event.stopPropagation();
}

interface Props {
  creatorSlug: string;
  agentSlug: string;
  agentName: string;
  agentGraphID: string;
  // A caller's own lookup of whether the workflow is already in the Library
  // (a listing page's) that has yet to answer: Add waits for it too.
  libraryLookupPending?: boolean;
  className?: string;
  variant?: ButtonProps["variant"];
  size?: ButtonProps["size"];
  /** Says under the button whose the workflow is, where there is room. */
  hasLine?: boolean;
}

export function AddToLibraryButton({
  creatorSlug,
  agentSlug,
  agentName,
  agentGraphID,
  libraryLookupPending = false,
  className,
  variant = "ghost",
  size = "small",
  hasLine = false,
}: Props) {
  const { isLoggedIn } = useAuth();
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const teams = useOrgTeamStore((s) => s.teams);
  const activeOrgID = useOrgTeamStore((s) => s.activeOrgID);
  const isLoaded = useOrgTeamStore((s) => s.isLoaded);
  const { offReason } = useOrgWork();
  const showOrgSettings = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const isTeamOrg = useOrgTeamStore(isTeamOrgActive);
  const {
    teamId: pickedTeamId,
    setTeamId,
    forgetCompanyWide,
    teamsFailed,
    retryTeams,
  } = useCreateTeamSelection();
  // Only a team organization has teams to pick between; a personal workspace
  // offers one Add, like its other create screens.
  const picksTeam = showOrgSettings && isTeamOrg;
  const {
    canAddCompanyWide,
    role,
    hasFailed: roleFailed,
    retry: retryRole,
  } = useCanAddCompanyWide(picksTeam);
  const orgs = useOrgTeamStore((s) => s.orgs);
  const orgName = orgs.find((org) => org.id === activeOrgID)?.name ?? "";
  const listedTeamIDs = useOrgTeamStore((s) => s.listedTeamIDs);
  const currentTeams = picksTeam
    ? sortTeams(
        teams.filter((team) => team.orgId === activeOrgID),
        listedTeamIDs ?? [],
      )
    : [];
  // That one Add names the default team, where the server files the row
  // anyway, so a workflow already added there is seen and Add hides.
  const personalTeamId = picksTeam
    ? null
    : (teams.find((team) => team.orgId === activeOrgID && team.isDefault)?.id ??
      null);
  const libraryListParams = { is_hidden: false, page_size: 1000 };

  const { data: libraryAgents, isLoading: isLibraryLoading } =
    useGetV2ListLibraryAgents(libraryListParams, {
      request: getTenantRequestInit(activeOrgID, null, isLoaded),
      query: {
        queryKey: getTeamScopedQueryKey(
          getGetV2ListLibraryAgentsQueryKey(libraryListParams),
          activeOrgID,
          null,
        ),
        enabled: isLoggedIn && isLoaded,
        select: (res) =>
          res.status === 200 ? (res.data as LibraryAgentResponse) : undefined,
      },
    });

  // Per-team header is chosen at click time, so add via the raw endpoint fn
  // (the generated hook binds its request options once, at hook creation).
  const { mutateAsync: addToLibrary, isPending } = useMutation({
    mutationFn: async ({ teamId }: { teamId: string | null }) => {
      const details = await getV2GetSpecificAgent(creatorSlug, agentSlug);
      if (details.status !== 200) {
        throw new Error("Failed to fetch workflow details");
      }
      const res = await postV2AddMarketplaceAgent(
        { store_listing_version_id: details.data.store_listing_version_id },
        getTenantRequestInit(activeOrgID, teamId),
      );
      return res.data as LibraryAgent;
    },
  });

  const { mutateAsync: removeFromLibrary } = useMutation({
    mutationFn: async (agent: LibraryAgent) =>
      deleteV2DeleteLibraryAgent(
        agent.id,
        getTenantRequestInit(
          agent.organization_id ?? null,
          agent.team_id ?? null,
        ),
      ),
  });

  if (!isLoggedIn) return null;

  const targets: { id: string | null; name: string }[] = [
    ...(picksTeam ? [] : [{ id: personalTeamId, name: orgName }]),
    ...currentTeams.map((team) => ({ id: team.id, name: team.name })),
    // Its own place, last, and never what the button offers by itself while
    // a team can still be added to.
    ...(canAddCompanyWide ? [{ id: null, name: orgName }] : []),
  ];
  const availableTargets = targets.filter(
    (target) =>
      !libraryAgents?.agents?.some(
        (agent) =>
          agent.graph_id === agentGraphID &&
          (agent.organization_id ?? null) === (activeOrgID ?? null) &&
          (agent.team_id ?? null) === target.id,
      ),
  );

  function canAddTo(teamId: string | null) {
    return availableTargets.some((target) => target.id === teamId);
  }

  // Without the teams, or the viewer's role, the places that lack the workflow
  // aren't all known.
  const hasNowhere = availableTargets.length === 0;
  const knowsPlaces = isLoaded && !teamsFailed && !roleFailed;
  if (knowsPlaces && !isLibraryLoading && hasNowhere) return null;
  const isCompact = size === "small";
  const tryAgain = teamsFailed ? (
    <TeamsNotLoaded onRetry={retryTeams} isCompact={isCompact} />
  ) : roleFailed ? (
    <TeamsNotLoaded
      message="Couldn't check whether you can add it company-wide."
      onRetry={retryRole}
      isCompact={isCompact}
    />
  ) : null;
  const isCheckingLibrary = isLibraryLoading || libraryLookupPending;

  async function handleAdd(teamId: string | null, event: React.MouseEvent) {
    event.stopPropagation();
    event.preventDefault();

    try {
      const data = await addToLibrary({ teamId });
      forgetCompanyWide();

      await queryClient.invalidateQueries({
        queryKey: getGetV2ListLibraryAgentsQueryKey(),
      });

      const place = picksTeam
        ? getWorkPlace({ organization_id: activeOrgID, team_id: teamId })
        : null;
      const addedToast = toast({
        title: place
          ? getAddedMessage(place)
          : `Workflow ${agentName} added to your library.`,
        description: (
          <>
            {place && getAddedLine(place, orgName, role)}
            <UndoActions
              libraryAgentID={data.id}
              libraryHref={getLibraryAgentHref(
                data.id,
                data.organization_id ?? activeOrgID ?? null,
                data.team_id ?? teamId,
              )}
              onUndo={async () => {
                try {
                  await removeFromLibrary(data);
                  await queryClient.invalidateQueries({
                    queryKey: getGetV2ListLibraryAgentsQueryKey(),
                  });
                  addedToast.dismiss();
                  toast({
                    title: "Action undone.",
                    variant: "info",
                    duration: 3000,
                  });
                } catch (undoError) {
                  Sentry.captureException(undoError);
                  toast({
                    title: "Failed to undo. Please try again.",
                    variant: "destructive",
                  });
                }
              }}
            />
          </>
        ),
        dismissable: false,
        duration: 10000,
      });
    } catch (error) {
      Sentry.captureException(error);
      toast({
        title: "Error",
        description: "Failed to add workflow to library. Please try again.",
        variant: "destructive",
      });
    }
  }

  const buttonClassName =
    variant === "ghost"
      ? // oxlint-disable-next-line design-system/no-restyle -- the quiet Add on a card keeps no hover fill; no Button variant is a bare text button
        `z-raised text-foreground-tertiary hover:border-transparent hover:bg-transparent hover:text-foreground-emphasis ${className ?? ""}`
      : className;

  // Solo users (no teams): original plain button, adds to their org context.
  // While the org/team store is still loading we render the same control but
  // disable it, so a team member can't click the solo button during the async
  // load window and accidentally add to org context instead of a team.
  if (
    !isLoaded ||
    teamsFailed ||
    currentTeams.length === 0 ||
    (roleFailed && hasNowhere)
  ) {
    const addButton = (
      <ReadOnlyReasonTooltip reason={offReason}>
        <Button
          variant={variant}
          size={size}
          loading={isPending}
          disabled={
            !isLoaded ||
            tryAgain !== null ||
            isCheckingLibrary ||
            offReason !== null
          }
          leftIcon={<Icon icon={PlusSignIcon} size={14} />}
          onClick={(event) => handleAdd(personalTeamId, event)}
          onKeyDown={stopPropagation}
          className={buttonClassName}
          aria-label={`Add ${agentName} to library`}
        >
          {isPending ? "Adding..." : "Add"}
        </Button>
      </ReadOnlyReasonTooltip>
    );
    // One that is off lets a press through, to the card behind it.
    if (!tryAgain && offReason === null) return addButton;
    return (
      <span
        onClick={stopPropagation}
        onKeyDown={stopPropagation}
        className="z-raised inline-flex flex-wrap items-center gap-2"
      >
        {addButton}
        {tryAgain}
      </span>
    );
  }

  // The picked team, or the first other one while it has the workflow.
  const primaryTarget =
    availableTargets.find((target) => target.id === pickedTeamId) ??
    availableTargets[0];
  const primaryTeamId = primaryTarget?.id ?? null;
  const primaryLabelName = primaryTarget?.name ?? "";
  const primaryPlace = findWorkPlace(
    { orgs, teams },
    activeOrgID,
    primaryTeamId,
  );

  return (
    <span
      onClick={stopPropagation}
      onKeyDown={stopPropagation}
      className="z-raised inline-flex flex-col gap-2"
    >
      <ReadOnlyReasonTooltip reason={offReason}>
        <SplitButton
          variant={variant}
          size={size}
          loading={isPending}
          disabled={isCheckingLibrary || offReason !== null}
          leftIcon={<Icon icon={PlusSignIcon} size={14} />}
          primaryLabel={isPending ? "Adding..." : `Add to ${primaryLabelName}`}
          primaryAriaLabel={`Add ${agentName} to ${primaryLabelName}`}
          menuAriaLabel="Change the team"
          onPrimaryClick={(event) => handleAdd(primaryTeamId, event)}
          buttonClassName={buttonClassName}
          renderMenu={(caret) => (
            <TeamMenu
              title="Add to"
              teams={currentTeams.filter(({ id }) => canAddTo(id))}
              selectedId={primaryTeamId}
              organizationName={orgName}
              organizationDetail={canAddTo(null) ? "In no team." : undefined}
              onSelect={setTeamId}
              trigger={caret}
            />
          )}
        />
      </ReadOnlyReasonTooltip>
      {hasLine && primaryPlace && (
        <Text
          variant="small"
          tone="secondary"
          className="w-0 min-w-full break-words"
        >
          {getAddedLine(primaryPlace, orgName, role)}
        </Text>
      )}
      {tryAgain}
    </span>
  );
}
