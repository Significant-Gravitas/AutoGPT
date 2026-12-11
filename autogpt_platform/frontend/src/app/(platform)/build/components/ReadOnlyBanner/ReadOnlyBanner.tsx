import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";
import { useBuilderTenantScope } from "../../hooks/useBuilderTenantScope";
import { useDuplicateGraph } from "../../hooks/useDuplicateGraph";
import { Cancel01Icon, Copy01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamPicker } from "@/components/contextual/TeamPicker/TeamPicker";
import { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";
import { CreateSurface } from "@/components/contextual/TeamPicker/helpers";

export function ReadOnlyBanner() {
  const { organizationId } = useBuilderTenantScope();
  const { teamId, setTeamId, hasTeams, isReady } = useCreateTeamSelection(
    CreateSurface.BuilderDuplicate,
    organizationId,
  );
  const { duplicate, isDuplicating, canDuplicate, isCheckingLibrary } =
    useDuplicateGraph(teamId);
  const [isDismissed, setIsDismissed] = useState(false);

  if (isDismissed) return null;

  // Show the Duplicate CTA immediately while we look up the library agent, only
  // falling back to the "add to library" hint once we know it can't be forked.
  const showDuplicate = canDuplicate || isCheckingLibrary;

  return (
    <div
      data-id="read-only-banner"
      role="status"
      aria-live="polite"
      className="absolute top-4 left-1/2 z-sticky flex w-max max-w-[calc(100vw-2rem)] -translate-x-1/2 flex-wrap items-center justify-center gap-3 rounded-3xl bg-surface px-4 py-2 shadow-lg select-none sm:flex-nowrap sm:rounded-pill"
    >
      <div className="px-2">
        <Text variant="body" tone="body">
          You&apos;re viewing a read-only copy of this workflow.
          <br />
          {showDuplicate
            ? "Duplicate it to make changes."
            : "Add it to your library to enable duplication."}
        </Text>
      </div>
      {showDuplicate && (
        <div className="flex items-center gap-2">
          {hasTeams ? (
            <TeamPicker
              surfaceKey={CreateSurface.BuilderDuplicate}
              value={teamId}
              onChange={setTeamId}
              hideLabel
              label="Duplicate into team"
              className="!h-9 w-40"
              wrapperClassName="!mb-0"
            />
          ) : null}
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
      <Button
        variant="ghost"
        size="icon"
        onClick={() => setIsDismissed(true)}
        aria-label="Dismiss"
        title="Dismiss"
      >
        <Icon icon={Cancel01Icon} className="h-4 w-4" />
      </Button>
    </div>
  );
}
