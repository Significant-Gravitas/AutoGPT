import { useBuilderTenantScope } from "../../hooks/useBuilderTenantScope";
import { useDuplicateGraph } from "../../hooks/useDuplicateGraph";
import { TeamActionButton } from "@/components/contextual/TeamPicker/TeamActionButton";
import { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";
import { BannerShell } from "./components/BannerShell";

export const READ_ONLY_TITLE =
  "You're viewing a read-only copy of this workflow.";

export function ReadOnlyBanner() {
  const { organizationId } = useBuilderTenantScope();
  const teamSelection = useCreateTeamSelection(organizationId);
  const { duplicate, isDuplicating, canDuplicate, isCheckingLibrary } =
    useDuplicateGraph(teamSelection.teamId);

  // Show the Duplicate CTA immediately while we look up the library agent, only
  // falling back to the "add to library" hint once we know it can't be forked.
  const showDuplicate = canDuplicate || isCheckingLibrary;

  return (
    <BannerShell
      title={READ_ONLY_TITLE}
      hint={
        showDuplicate
          ? "Duplicate it to make changes."
          : "Add it to your library to enable duplication."
      }
    >
      {showDuplicate && (
        <TeamActionButton
          action="duplicate"
          selection={teamSelection}
          onClick={duplicate}
          isBusy={isDuplicating}
          isDisabled={!canDuplicate}
          size="small"
          hasLine={false}
          className="max-sm:order-last max-sm:w-full sm:max-w-72"
        />
      )}
    </BannerShell>
  );
}
