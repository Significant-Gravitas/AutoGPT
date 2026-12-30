import { Button } from "@/components/atoms/Button/Button";

interface Props {
  /** The plan and cancel flow, when the card has no button for it. */
  cancelHref?: string;
  /** Something waits on the person behind the receipt. */
  hasWaiting: boolean;
  onShowWaiting: () => void;
}

/** The quiet links under the card's buttons: the way to cancel, in plain
 *  sight, and the way to what waits behind the receipt. */
export function ReceiptFoot({ cancelHref, hasWaiting, onShowWaiting }: Props) {
  if (!cancelHref && !hasWaiting) return null;
  return (
    <div className="mt-1 flex flex-wrap justify-center gap-x-1">
      {cancelHref ? (
        <Button
          as="NextLink"
          href={cancelHref}
          variant="ghost"
          size="small"
          tone="body"
        >
          Change plan or cancel
        </Button>
      ) : null}
      {hasWaiting ? (
        <Button
          variant="ghost"
          size="small"
          tone="body"
          onClick={onShowWaiting}
        >
          Show what needs you
        </Button>
      ) : null}
    </div>
  );
}
