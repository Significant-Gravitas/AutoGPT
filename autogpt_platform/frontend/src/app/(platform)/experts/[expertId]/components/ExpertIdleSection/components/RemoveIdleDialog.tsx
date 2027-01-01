import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

interface Props {
  expertName: string;
  open: boolean;
  onClose: () => void;
  onConfirm: () => void;
}

export function RemoveIdleDialog({
  expertName,
  open,
  onClose,
  onConfirm,
}: Props) {
  function setOpen(next: boolean) {
    if (!next) onClose();
  }

  return (
    <Dialog
      title="Remove idle instructions"
      controlled={{ isOpen: open, set: setOpen }}
    >
      <Dialog.Content>
        <Text variant="body" tone="secondary">
          {expertName} stops running them, and the settings are deleted. Pause
          keeps them instead.
        </Text>
        <Dialog.Footer>
          <Button size="small" variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button size="small" variant="destructive" onClick={onConfirm}>
            Remove idle instructions
          </Button>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
