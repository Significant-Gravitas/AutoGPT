import { useBuilderTenantScope } from "../../hooks/useBuilderTenantScope";
import { useDuplicateGraph } from "../../hooks/useDuplicateGraph";
import { TeamActionButton } from "@/components/contextual/TeamPicker/TeamActionButton";
import { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";
import { useIsReadOnlyGraph } from "../../hooks/useIsReadOnlyGraph";
import { BannerShell } from "./components/BannerShell";

export const READ_ONLY_TITLE =
  "You're viewing a read-only copy of this workflow.";

export const STARTS_FROM_TRIGGER =
  "It starts from a trigger, so you can't run it from here.";

interface Props {
  startsFromTrigger?: boolean;
}

export function ReadOnlyBanner({ startsFromTrigger = false }: Props) {
  const { organizationId } = useBuilderTenantScope();
  const { keptBy } = useIsReadOnlyGraph();
  const teamSelection = useCreateTeamSelection(organizationId);
  const { duplicate, isDuplicating, canDuplicate, isCheckingLibrary } =
    useDuplicateGraph(teamSelection.teamId);

  // Show the Duplicate CTA immediately while we look up the library agent, only
  // falling back to the "add to library" hint once we know it can't be forked.
  const showDuplicate = canDuplicate || isCheckingLibrary;

  const ownHint = showDuplicate
    ? "Duplicate it to make changes."
    : "Add it to your library to enable duplication.";
  const companyHint = startsFromTrigger
    ? STARTS_FROM_TRIGGER
    : `${keptBy}'s owner and admins change it.${
        showDuplicate ? " Duplicate it to a team to change your own." : ""
      }`;

  return (
    <BannerShell
      title={
        keptBy === null
          ? READ_ONLY_TITLE
          : `This workflow belongs to all of ${keptBy}.`
      }
      hint={keptBy === null ? ownHint : companyHint}
    >
      {showDuplicate && (
        <TeamActionButton
          action="duplicate"
          selection={teamSelection}
          onClick={duplicate}
          isBusy={isDuplicating}
          isDisabled={!canDuplicate}
          size="small"
          className="max-sm:order-last max-sm:w-full sm:max-w-96"
        />
      )}
    </BannerShell>
  );
}
