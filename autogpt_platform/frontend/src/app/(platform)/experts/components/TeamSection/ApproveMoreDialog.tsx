import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { type ExpertPlace, useApproveMoreDialog } from "./useApproveMoreDialog";

interface Props {
  place: ExpertPlace;
  expertName: string;
  /** Why it can't be done now; the button is then off. */
  offReason: string | null;
  isOpen: boolean;
  isPending: boolean;
  onOpenChange: (open: boolean) => void;
  onApprove: () => void;
}

/** Asks before a team's expert may spend past its threshold: the same on Home and
 *  on the expert's page. */
export function ApproveMoreDialog({
  place,
  expertName,
  offReason,
  isOpen,
  isPending,
  onOpenChange,
  onApprove,
}: Props) {
  const { question, isMissing, isAsking, retry } = useApproveMoreDialog(
    place,
    expertName,
    isOpen,
  );

  return (
    <Dialog
      title={`Let ${expertName} spend more?`}
      className="max-w-[34rem] min-w-0"
      controlled={{ isOpen, set: onOpenChange }}
    >
      <Dialog.Content>
        {question ? (
          <Text variant="body">{question}</Text>
        ) : isMissing ? (
          <div className="flex items-center justify-between gap-3">
            <Text variant="body" role="alert" className="min-w-0 flex-1">
              Couldn&apos;t load {expertName}&apos;s limits.
            </Text>
            <Button
              variant="secondary"
              size="small"
              loading={isAsking}
              onClick={retry}
              className="shrink-0"
            >
              Try again
            </Button>
          </div>
        ) : (
          <div className="flex flex-col gap-2" aria-busy>
            <Skeleton className="h-4 w-full" />
            <Skeleton className="h-4 w-2/3" />
          </div>
        )}
        <Dialog.Footer>
          <Button
            variant="secondary"
            size="small"
            onClick={() => onOpenChange(false)}
          >
            Not now
          </Button>
          <WorkButton
            offReason={offReason}
            variant="primary"
            size="small"
            loading={isPending}
            disabled={!question}
            onClick={onApprove}
          >
            Approve more
          </WorkButton>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
