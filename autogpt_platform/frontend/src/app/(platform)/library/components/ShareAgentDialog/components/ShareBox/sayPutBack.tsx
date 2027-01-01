import { toast as sonnerToast } from "sonner";

import { Button } from "@/components/atoms/Button/Button";
import { toast } from "@/components/molecules/Toast/use-toast";

const PUT_BACK_KEY = "share-put-back";
const PUT_BACK_MS = 10_000;

/** Says what a team now has, and offers the way back. */
export function sayPutBack(args: {
  teamName: string;
  words: string;
  onUndo: () => void;
}) {
  // A day stays on one line.
  const words = args.words.replace(/ (?=\d)/g, "\u00a0");
  toast({
    title: `${args.teamName} now has it ${words}.`,
    variant: "success",
    duration: PUT_BACK_MS,
    replaceKey: PUT_BACK_KEY,
    action: (
      <Button variant="secondary" size="small" onClick={args.onUndo}>
        Undo
      </Button>
    ),
  });
}

/** Its Undo would take back whatever was done since. */
export function closePutBack() {
  sonnerToast.dismiss(PUT_BACK_KEY);
}
