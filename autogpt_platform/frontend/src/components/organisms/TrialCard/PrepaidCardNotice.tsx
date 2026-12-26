import type { TrialStatusResponse } from "@/app/api/__generated__/models/trialStatusResponse";
import {
  Alert,
  AlertDescription,
  AlertTitle,
} from "@/components/molecules/Alert/Alert";

interface Props {
  trial: TrialStatusResponse | undefined;
  className?: string;
}

// For a trial still on offer after its last card was refused: why it hasn't
// started, and what will start it.
export function PrepaidCardNotice({ trial, className }: Props) {
  if (trial?.rejection_reason !== "prepaid_card") return null;
  return (
    <Alert variant="warning" role="status" className={className}>
      <AlertTitle>Trials don’t accept prepaid cards</AlertTitle>
      <AlertDescription>
        Your trial hasn’t started and nothing was charged. Use a credit or debit
        card to start it.
      </AlertDescription>
    </Alert>
  );
}
