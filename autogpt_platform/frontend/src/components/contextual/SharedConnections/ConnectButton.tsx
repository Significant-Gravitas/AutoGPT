import { PlusSignIcon } from "@hugeicons/core-free-icons";

import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  // Whom it connects for, as a button says it.
  name: string;
  isPrimary?: boolean;
  // Why nothing new can be connected.
  stopped: string | null;
  // The reason in a few words, on hovering it, where the page says the
  // sentence already. Only while it is stopped.
  hint?: string | null;
  onClick: () => void;
}

export function ConnectButton({
  name,
  isPrimary,
  stopped,
  hint = null,
  onClick,
}: Props) {
  return (
    <>
      <ReadOnlyReasonTooltip reason={stopped && hint}>
        <Button
          variant={isPrimary ? "primary" : "secondary"}
          size="small"
          leadingIcon={PlusSignIcon}
          disabled={stopped !== null}
          className="w-fit"
          onClick={onClick}
        >
          Connect for {name}
        </Button>
      </ReadOnlyReasonTooltip>
      {stopped && !hint ? (
        <Text variant="small" tone="muted">
          {stopped}
        </Text>
      ) : null}
    </>
  );
}
