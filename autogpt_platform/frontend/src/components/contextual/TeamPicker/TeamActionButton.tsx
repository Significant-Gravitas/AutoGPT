"use client";

import { Button } from "@/components/atoms/Button/Button";
import { SplitButton } from "@/components/atoms/SplitButton/SplitButton";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { PlaceLabel } from "./PlaceLabel";
import {
  ACTION_WORDS,
  WORKFLOW_LIST_NOTE,
  type TeamAction,
} from "./teamActions";
import { TeamMenu } from "./TeamMenu";
import { TeamsNotLoaded } from "./TeamsNotLoaded";
import type { useCreateTeamSelection } from "./useCreateTeamSelection";
import { useTeamActionButton } from "./useTeamActionButton";

interface Props {
  action: TeamAction;
  // What the form's `useCreateTeamSelection` says.
  selection: ReturnType<typeof useCreateTeamSelection>;
  /** Left out where the button submits its form. */
  onClick?: () => void;
  isBusy: boolean;
  isDisabled: boolean;
  size?: "small" | "large";
  /** Whether the line under the button says who gets it. */
  hasLine?: boolean;
  isInDialog?: boolean;
  className?: string;
  "data-id"?: string;
  "data-testid"?: string;
}

/** The last button of a form that makes something. In a company it says where
 *  that goes, and its arrow changes the team. */
export function TeamActionButton({
  action,
  selection,
  onClick,
  isBusy,
  isDisabled,
  size = "large",
  hasLine = true,
  isInDialog = false,
  className,
  ...ids
}: Props) {
  const { place, teams, organizationName, companyWideDetail, line } =
    useTeamActionButton({ action, selection, hasLine });
  const { teamId, setTeamId, teamsFailed, retryTeams, isLoadingTeams } =
    selection;
  const words = ACTION_WORDS[action];
  const type = onClick ? "button" : "submit";

  if (!place) {
    return (
      <div className={cn("flex min-w-0 flex-col gap-2", className)}>
        <Button
          {...ids}
          type={type}
          variant="primary"
          size={size}
          loading={isBusy || isLoadingTeams}
          disabled={isDisabled || isBusy || !selection.isReady}
          onClick={onClick}
          className="w-full"
        >
          {isBusy ? words.busy : words.own}
        </Button>
        {teamsFailed && (
          <TeamsNotLoaded onRetry={retryTeams} className="justify-center" />
        )}
      </div>
    );
  }

  return (
    <div className={cn("flex min-w-0 flex-col gap-2", className)}>
      <SplitButton
        {...ids}
        type={type}
        size={size}
        loading={isBusy}
        disabled={isDisabled || !selection.isReady}
        onPrimaryClick={onClick}
        primaryLabel={
          isBusy ? words.busy : <PlaceLabel action={action} place={place} />
        }
        menuAriaLabel="Change the team"
        className="w-full min-w-0"
        menu={(caret) => (
          <TeamMenu
            title={words.title}
            teams={teams}
            selectedId={teamId}
            organizationName={organizationName}
            organizationDetail={companyWideDetail}
            note={action === "folder" ? undefined : WORKFLOW_LIST_NOTE}
            onSelect={setTeamId}
            align="end"
            isInDialog={isInDialog}
            trigger={caret}
          />
        )}
      />
      {line && (
        <Text
          variant="small"
          tone="secondary"
          className="text-center break-words"
        >
          {line}
        </Text>
      )}
    </div>
  );
}
