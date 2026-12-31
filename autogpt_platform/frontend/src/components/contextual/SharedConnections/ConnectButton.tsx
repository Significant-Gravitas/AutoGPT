import { PlusSignIcon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  // Whom it connects for, as a button says it.
  name: string;
  isPrimary?: boolean;
  // Why nothing new can be connected.
  stopped: string | null;
  onClick: () => void;
}

export function ConnectButton({ name, isPrimary, stopped, onClick }: Props) {
  return (
    <>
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
      {stopped ? (
        <Text variant="small" tone="muted">
          {stopped}
        </Text>
      ) : null}
    </>
  );
}
