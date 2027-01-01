import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import Link from "next/link";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  icon: IconSvgElement;
  title: string;
  detail?: string;
  /** Where it leads, or what it does. */
  action: string | (() => void);
}

const ROW =
  "flex w-full items-center gap-3 rounded-sm border-t border-separator pt-4 text-left focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none";

// A row of a panel that leads somewhere.
export function ActionRow({ icon, title, detail, action }: Props) {
  const content = (
    <>
      <Icon icon={icon} size={20} tone="secondary" className="shrink-0" />
      <span className="flex min-w-0 flex-1 flex-col">
        <Text as="span" variant="body" weight="medium">
          {title}
        </Text>
        {detail ? (
          <Text as="span" variant="small" tone="muted">
            {detail}
          </Text>
        ) : null}
      </span>
      <Icon
        icon={ArrowRight01Icon}
        size={16}
        tone="secondary"
        className="shrink-0"
      />
    </>
  );
  return typeof action === "string" ? (
    <Link href={action} className={ROW}>
      {content}
    </Link>
  ) : (
    <button type="button" onClick={action} className={ROW}>
      {content}
    </button>
  );
}
