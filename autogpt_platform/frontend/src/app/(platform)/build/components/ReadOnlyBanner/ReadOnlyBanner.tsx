import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { Button } from "@/components/atoms/Button/Button";
import { useBuilderTenantScope } from "../../hooks/useBuilderTenantScope";
import { useDuplicateGraph } from "../../hooks/useDuplicateGraph";
import { ACTION_WORDS } from "@/components/contextual/TeamPicker/teamActions";
import { TeamActionButton } from "@/components/contextual/TeamPicker/TeamActionButton";
import { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { BuilderPlanNotice } from "../BuilderActions/components/BuilderPlanNotice/BuilderPlanNotice";
import { BannerShell } from "./components/BannerShell";

export const READ_ONLY_TITLE =
  "You're viewing a read-only copy of this workflow.";

export function ReadOnlyBanner() {
  const { organizationId } = useBuilderTenantScope();
  const teamSelection = useCreateTeamSelection(organizationId);
  const { offReason } = useOrgWork(organizationId);
  const { duplicate, isDuplicating, canDuplicate, isCheckingLibrary } =
    useDuplicateGraph(teamSelection.teamId);

  // Show the Duplicate CTA immediately while we look up the library agent, only
  // falling back to the "add to library" hint once we know it can't be forked.
  const showDuplicate = canDuplicate || isCheckingLibrary;

  return (
    <>
      <BannerShell
        title={READ_ONLY_TITLE}
        hint={
          showDuplicate
            ? "Duplicate it to make changes."
            : "Add it to your library to enable duplication."
        }
      >
        {showDuplicate &&
          (offReason ? (
            <ReadOnlyReasonTooltip reason={offReason}>
              <Button type="button" size="small" disabled>
                {ACTION_WORDS.duplicate.own}
              </Button>
            </ReadOnlyReasonTooltip>
          ) : (
            <TeamActionButton
              action="duplicate"
              selection={teamSelection}
              onClick={duplicate}
              isBusy={isDuplicating}
              isDisabled={!canDuplicate}
              size="small"
              className="max-sm:order-last max-sm:w-full sm:max-w-96"
            />
          ))}
      </BannerShell>
      {offReason ? (
        <div className="absolute bottom-20 left-1/2 z-canvas-toolbar w-max -translate-x-1/2 sm:bottom-4">
          <BuilderPlanNotice organizationID={organizationId} status={null} />
        </div>
      ) : null}
    </>
  );
}
