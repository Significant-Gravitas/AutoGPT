import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

interface Props {
  expertName: string;
  /** A sentence. Null when it isn't known. */
  whoPausedIt: string | null;
  isOpen: boolean;
  isPending: boolean;
  onOpenChange: (open: boolean) => void;
  onResume: () => void;
}

/** Asks before a pause that somebody wanted is ended: the same on Home, on the
 *  expert's page and from its dots. */
export function ResumeTeamExpertDialog({
  expertName,
  whoPausedIt,
  isOpen,
  isPending,
  onOpenChange,
  onResume,
}: Props) {
  return (
    <Dialog
      title={`Resume ${expertName}?`}
      className="max-w-[34rem] min-w-0"
      controlled={{ isOpen, set: onOpenChange }}
    >
      <Dialog.Content>
        <Text variant="body">
          {whoPausedIt ? `${whoPausedIt} ` : ""}Once resumed, its routines,
          workflows and paid tools run again for everyone in the team, and its
          limits count from zero.
        </Text>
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
            loading={isPending}
            onClick={onResume}
          >
            Resume
          </Button>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
