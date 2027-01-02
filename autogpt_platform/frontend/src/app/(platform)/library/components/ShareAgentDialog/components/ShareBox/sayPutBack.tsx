import { Button } from "@/components/atoms/Button/Button";
import { toast } from "@/components/molecules/Toast/use-toast";

const PUT_BACK_MS = 10_000;

// Not by a key they share: Sonner closes a message over two frames, and would
// take the next one with it if that came in between.
let shown: ReturnType<typeof toast> | null = null;

/** Says what a team now has, and offers the way back. */
export function sayPutBack(args: {
  teamName: string;
  words: string;
  onUndo: () => void;
}) {
  // A day stays on one line.
  const words = args.words.replace(/ (?=\d)/g, "\u00a0");
  shown = toast({
    title: `${args.teamName} now has it ${words}.`,
    variant: "success",
    duration: PUT_BACK_MS,
    action: (
      <Button variant="secondary" size="small" onClick={args.onUndo}>
        Undo
      </Button>
    ),
  });
}

/** Its Undo would take back whatever was done since. */
export function closePutBack() {
  shown?.dismiss();
  shown = null;
}
