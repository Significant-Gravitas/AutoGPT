import type { ExpertReadOnlyReason } from "@/app/(platform)/copilot/useExpertMap";
import { ArchiveIcon, CloudOffIcon } from "@hugeicons/core-free-icons";
import { ReadOnlyNotice } from "./ReadOnlyNotice";

type Props = {
  expertName: string;
  reason: ExpertReadOnlyReason;
};

// Only `fired` is a fact we can state. An absent id may have been deleted or
// never have been ours, so it gets neutral copy rather than a firing we can't
// confirm; a failed roster read is explicitly temporary.
const NOTICE_COPY: Record<ExpertReadOnlyReason, (name: string) => string> = {
  fired: (name) => `${name} was fired — this thread is read-only`,
  unavailable: (name) =>
    `${name} is temporarily unavailable — this thread is read-only`,
  unknown: (name) =>
    `${name} is no longer available — this thread is read-only`,
};

export function ArchivedExpertNotice({ expertName, reason }: Props) {
  return (
    <ReadOnlyNotice
      icon={reason === "unavailable" ? CloudOffIcon : ArchiveIcon}
      testID="archived-expert-notice"
    >
      {NOTICE_COPY[reason](expertName)}
    </ReadOnlyNotice>
  );
}
