import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

interface Props {
  teamName: string;
  isOpen: boolean;
  isLeaving: boolean;
  onOpenChange: (open: boolean) => void;
  onConfirm: () => void;
}

export function LeaveTeamDialog({
  teamName,
  isOpen,
  isLeaving,
  onOpenChange,
  onConfirm,
}: Props) {
  return (
    <Dialog
      title="Leave team"
      styling={{ maxWidth: "26rem" }}
      controlled={{
        isOpen,
        set: (open) => {
          if (!open && !isLeaving) onOpenChange(false);
        },
      }}
    >
      <Dialog.Content>
        <Text variant="body">
          Leave {teamName}? Workflows others in the team use go to someone in
          it. Everything else you have in this team, including your chats,
          files, runs and experts, is deleted. This can&apos;t be undone.
        </Text>
        <div className="flex justify-end gap-2 pt-4">
          <Button
            variant="secondary"
            onClick={() => onOpenChange(false)}
            disabled={isLeaving}
          >
            Cancel
          </Button>
          <Button variant="destructive" loading={isLeaving} onClick={onConfirm}>
            Leave team
          </Button>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
