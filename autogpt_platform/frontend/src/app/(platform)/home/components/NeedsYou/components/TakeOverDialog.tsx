import { useListTeamExpertRoutines } from "@/app/api/__generated__/endpoints/experts/experts";
import type { HomeTeamExpertAction } from "@/app/api/__generated__/models/homeTeamExpertAction";
import { okData } from "@/app/api/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { humanizeCronExpression } from "@/lib/cron-expression-utils";

interface Props {
  action: HomeTeamExpertAction;
  expertName: string;
  isOpen: boolean;
  isPending: boolean;
  onOpenChange: (open: boolean) => void;
  onTakeOver: () => void;
}

/** Shows what the routine does before someone takes responsibility for it: it
 *  runs on their usage from then on, by instructions somebody else wrote. */
export function TakeOverDialog({
  action,
  expertName,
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

  return (
    <Dialog
      title={routine ? `Take over “${routine.title}”?` : "Take it over?"}
      className="max-w-[34rem] min-w-0"
      controlled={{ isOpen, set: onOpenChange }}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-4">
          <Text variant="body">
            From now on it runs on your usage, with the accounts that were
            picked for it. Everyone in the team who can work with {expertName}{" "}
            can read what it finds.
          </Text>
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
            onClick={() => onOpenChange(false)}
          >
            Not now
          </Button>
          <Button
            variant="primary"
            size="small"
            disabled={!routine}
            loading={isPending}
            onClick={onTakeOver}
          >
            Take it over
          </Button>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
