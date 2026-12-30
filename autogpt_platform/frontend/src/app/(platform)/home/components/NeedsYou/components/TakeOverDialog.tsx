import { useListTeamExpertRoutines } from "@/app/api/__generated__/endpoints/experts/experts";
import type { HomeTeamExpertAction } from "@/app/api/__generated__/models/homeTeamExpertAction";
import { okData } from "@/app/api/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { RoutineNotice } from "@/components/molecules/RoutineNotice/RoutineNotice";
import { humanizeCronExpression } from "@/lib/cron-expression-utils";
import { useState } from "react";

interface Props {
  action: HomeTeamExpertAction;
  isOpen: boolean;
  isPending: boolean;
  onOpenChange: (open: boolean) => void;
  /** Takes over the routine as it is shown, and says whether that worked. */
  onTakeOver: (version: string) => Promise<boolean>;
}

/** Shows what the routine does before someone takes responsibility for it: it
 *  runs on their usage from then on, by instructions somebody else wrote. */
export function TakeOverDialog({
  action,
  isOpen,
  isPending,
  onOpenChange,
  onTakeOver,
}: Props) {
  const query = useListTeamExpertRoutines(
    action.organization_id,
    action.team_id,
    action.expert_id,
    {
      query: {
        enabled: isOpen,
        staleTime: 0,
        select: (response) =>
          okData(response)?.routines.find((r) => r.id === action.routine_id) ??
          null,
      },
    },
  );
  const routine = query.data;
  const [refused, setRefused] = useState<string | null>(null);
  const hasChanged = !!refused && !!routine && routine.version !== refused;

  function handleOpenChange(open: boolean) {
    if (!open) setRefused(null);
    onOpenChange(open);
  }

  async function handleTakeOver(version: string) {
    if (await onTakeOver(version)) return;
    setRefused(version);
    await query.refetch();
  }

  return (
    <Dialog
      title={routine ? `Take over “${routine.title}”?` : "Take it over?"}
      className="max-w-[34rem] min-w-0"
      controlled={{ isOpen, set: handleOpenChange }}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-4">
          {hasChanged ? (
            <Text variant="body" weight="medium" role="status">
              It has changed since you opened this. Here is how it is now.
            </Text>
          ) : null}
          {routine ? (
            <div className="flex flex-col gap-1">
              <Text variant="body" weight="medium">
                What it does
              </Text>
              <Text
                variant="body"
                tone="secondary"
                className="max-h-60 overflow-y-auto break-words whitespace-pre-wrap"
              >
                {routine.prompt}
              </Text>
              {routine.crons.length ? (
                <Text variant="small" tone="muted">
                  {routine.crons.map(humanizeCronExpression).join(", ")}
                  {routine.timezone ? ` (${routine.timezone})` : ""}
                </Text>
              ) : routine.run_at ? (
                <Text variant="small" tone="muted">
                  Once, on {new Date(routine.run_at).toLocaleString()}
                </Text>
              ) : null}
              <Text variant="body" weight="medium" className="mt-3">
                What you take on
              </Text>
              <RoutineNotice notice={routine.notice ?? ""} />
            </div>
          ) : query.isLoading ? (
            <Skeleton className="h-24 w-full" />
          ) : (
            <Text variant="body" tone="error">
              What it does could not be loaded. Close this and try again.
            </Text>
          )}
        </div>
        <Dialog.Footer>
          <Button
            variant="secondary"
            size="small"
            onClick={() => handleOpenChange(false)}
          >
            Not now
          </Button>
          <Button
            variant="primary"
            size="small"
            disabled={!routine}
            loading={isPending}
            onClick={() => routine && void handleTakeOver(routine.version)}
          >
            Take it over
          </Button>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
