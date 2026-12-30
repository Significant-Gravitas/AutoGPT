import { useId } from "react";

import { Text } from "@/components/atoms/Text/Text";
import { DropdownMenuItem } from "@/components/molecules/DropdownMenu/DropdownMenu";

interface Props {
  label: string;
  reason: string;
}

// A menu's action that is off. Kept in the menu's arrow-key order, unlike a
// disabled item, so the reason is heard as well as seen.
export function OffMenuItem({ label, reason }: Props) {
  const reasonID = useId();
  return (
    <DropdownMenuItem
      aria-disabled
      aria-describedby={reasonID}
      onClick={(event) => event.stopPropagation()}
      onSelect={(event) => event.preventDefault()}
    >
      <div className="flex max-w-64 flex-col gap-0.5">
        <Text variant="body" tone="disabled">
          {label}
        </Text>
        <Text id={reasonID} variant="small" tone="muted">
          {reason}
        </Text>
      </div>
    </DropdownMenuItem>
  );
}
