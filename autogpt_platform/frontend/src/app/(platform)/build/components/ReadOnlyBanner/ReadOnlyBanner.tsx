import { Button } from "@/components/atoms/Button/Button";
import { useBuilderTenantScope } from "../../hooks/useBuilderTenantScope";
import { useDuplicateGraph } from "../../hooks/useDuplicateGraph";
import { Copy01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamPicker } from "@/components/contextual/TeamPicker/TeamPicker";
import { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";
import { CreateSurface } from "@/components/contextual/TeamPicker/helpers";
import { BannerShell } from "./components/BannerShell";

export const READ_ONLY_TITLE =
  "You're viewing a read-only copy of this workflow.";

export function ReadOnlyBanner() {
  const { organizationId } = useBuilderTenantScope();
  const { teamId, setTeamId, hasTeams, isReady } = useCreateTeamSelection(
    CreateSurface.BuilderDuplicate,
    organizationId,
  );
  const { duplicate, isDuplicating, canDuplicate, isCheckingLibrary } =
    useDuplicateGraph(teamId);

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
            surfaceKey={CreateSurface.BuilderDuplicate}
            hasTeams={hasTeams}
            value={teamId}
            onChange={setTeamId}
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
            disabled={!canDuplicate || !isReady}
            leftIcon={<Icon icon={Copy01Icon} className="size-4" />}
          >
            Duplicate
          </Button>
        </div>
      )}
    </BannerShell>
  );
}
