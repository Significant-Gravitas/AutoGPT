import { Button } from "@/components/atoms/Button/Button";
import { useBuilderTenantScope } from "../../hooks/useBuilderTenantScope";
import { useDuplicateGraph } from "../../hooks/useDuplicateGraph";
import { Copy01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamPicker } from "@/components/contextual/TeamPicker/TeamPicker";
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
        <div className="flex items-center gap-2">
          <TeamPicker
            selection={teamSelection}
            organizationOption="company-wide"
            hideLabel
            label="Duplicate into team"
            className="!h-9 w-40"
            wrapperClassName="!mb-0"
          />
          <Button
            variant="primary"
            size="small"
            onClick={duplicate}
            loading={isDuplicating}
            disabled={!canDuplicate || !teamSelection.isReady}
            leftIcon={<Icon icon={Copy01Icon} className="size-4" />}
          >
            Duplicate
          </Button>
        </div>
      )}
    </BannerShell>
  );
}
