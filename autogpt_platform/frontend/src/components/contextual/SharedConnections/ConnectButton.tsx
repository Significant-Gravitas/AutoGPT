import { PlusSignIcon } from "@hugeicons/core-free-icons";

import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  // Whom it connects for, as a button says it.
  name: string;
  isPrimary?: boolean;
  /** Why nothing new can be connected, said under the button. */
  stopped?: string | null;
  /** The same on hover, where the page says it elsewhere. */
  offReason?: string | null;
  onClick: () => void;
}

export function ConnectButton({
  name,
  isPrimary,
  stopped = null,
  offReason = null,
  onClick,
}: Props) {
  return (
    <>
      <ReadOnlyReasonTooltip reason={offReason}>
        <Button
          variant={isPrimary ? "primary" : "secondary"}
          size="small"
          leadingIcon={PlusSignIcon}
          disabled={stopped !== null || offReason !== null}
          className="w-fit"
          onClick={onClick}
        >
          Connect for {name}
        </Button>
      </ReadOnlyReasonTooltip>
      {stopped ? (
        <Text variant="small" tone="muted">
          {stopped}
        </Text>
      ) : null}
    </>
  );
}
