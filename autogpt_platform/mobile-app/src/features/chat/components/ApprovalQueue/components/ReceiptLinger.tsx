import { useMountEffect } from "@/lib/useMountEffect";

// Long enough to read the last answer before the card goes.
const LINGER_MS = 1_500;

interface Props {
  onDone: () => void;
}

/** Mounted once every card is answered; clears the receipts after a moment. */
export function ReceiptLinger({ onDone }: Props) {
  useMountEffect(() => {
    const timer = setTimeout(onDone, LINGER_MS);
    return () => clearTimeout(timer);
  });
  return null;
}
