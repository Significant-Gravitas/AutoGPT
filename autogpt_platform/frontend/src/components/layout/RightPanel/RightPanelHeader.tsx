import { Cancel01Icon } from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import type { ReactNode } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  title: string;
  icon?: IconSvgElement;
  /** Buttons shown before the close button. */
  actions?: ReactNode;
  closeLabel: string;
  onClose: () => void;
}

// The bar at the top of a docked panel: what it is, its own actions, and a
// close button.
export function RightPanelHeader({
  title,
  icon,
  actions,
  closeLabel,
  onClose,
}: Props) {
  return (
    <div className="flex h-11 shrink-0 items-center gap-2 border-b border-border-base px-3">
      {icon ? <Icon icon={icon} size={16} tone="brand" /> : null}
      <Text
        variant="body"
        weight="medium"
        tone="primary"
        as="h2"
        className="min-w-0 flex-1 truncate"
      >
        {title}
      </Text>
      <div className="flex shrink-0 items-center gap-0.5">
        {actions}
        <Button
          type="button"
          variant="ghost"
          size="icon-bar"
          shape="soft"
          leadingIcon={Cancel01Icon}
          aria-label={closeLabel}
          onClick={onClose}
        />
      </div>
    </div>
  );
}
