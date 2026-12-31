import type { IconSvgElement } from "@hugeicons/react";
import type { ReactNode } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  icon: IconSvgElement;
  title: string;
  detail?: string;
  /** At the end of the line. */
  children?: ReactNode;
  /** Under the text on a phone, at the end of the line on a computer. */
  button?: ReactNode;
}

export function IconRow({ icon, title, detail, children, button }: Props) {
  return (
    <li className="flex items-center gap-3 py-2.5">
      <span
        aria-hidden
        className="flex size-8 shrink-0 items-center justify-center self-start rounded-lg border border-border-base lg:self-auto"
      >
        <Icon icon={icon} size={16} tone="secondary" />
      </span>
      <span className="flex min-w-0 flex-1 flex-col items-start gap-2 lg:flex-row lg:items-center lg:justify-between lg:gap-3">
        <span className="flex min-w-0 flex-col [overflow-wrap:anywhere]">
          <Text as="span" variant="body">
            {title}
          </Text>
          {detail ? (
            <Text as="span" variant="small" tone="muted">
              {detail}
            </Text>
          ) : null}
        </span>
        {button}
      </span>
      {children}
    </li>
  );
}
