"use client";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { Tick02Icon } from "@hugeicons/core-free-icons";

// On a row the person changed, until the card is confirmed. The change is
// sent only then, so the row is updated, not saved.
export function UpdatedMark() {
  return (
    <Text
      variant="small"
      tone="success"
      as="span"
      className="inline-flex items-center gap-1"
    >
      <Icon icon={Tick02Icon} size={12} />
      Updated
    </Text>
  );
}
