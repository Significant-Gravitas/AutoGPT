import type { IconSvgElement } from "@hugeicons/react";
import { useId } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { DropdownMenuItem } from "@/components/molecules/DropdownMenu/DropdownMenu";

interface Props {
  label: string;
  reason: string;
  icon?: IconSvgElement;
}

// A menu's action that is off. Kept in the menu's arrow-key order, unlike a
// disabled item, so the reason is heard as well as seen.
export function OffMenuItem({ label, reason, icon }: Props) {
  const reasonID = useId();
  return (
    <DropdownMenuItem
      aria-disabled
      aria-describedby={reasonID}
      onClick={(event) => event.stopPropagation()}
      onSelect={(event) => event.preventDefault()}
    >
      {icon ? (
        <Icon
          icon={icon}
          size={16}
          tone="disabled"
          className="mr-2 shrink-0 self-start"
        />
      ) : null}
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
