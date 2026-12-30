import { ArrowRight01Icon, PlusSignIcon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { StartOrganizationDialog } from "@/components/contextual/StartOrganization/StartOrganizationDialog";
import type { StartOffer } from "@/components/contextual/StartOrganization/useStartOffer";

interface Props {
  offer: StartOffer;
}

/** The way into an organization for somebody in none who may make one. */
export function AskRow({ offer }: Props) {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <li>
      <button
        type="button"
        onClick={() => setIsOpen(true)}
        className="flex w-full items-center gap-3 rounded-2xl p-4 text-left transition-colors outline-none hover:bg-surface-hover focus-visible:ring-1 focus-visible:ring-focus focus-visible:ring-inset"
      >
        <span className="flex size-10 shrink-0 items-center justify-center rounded-full border border-dashed border-border-strong">
          <Icon icon={PlusSignIcon} size={16} tone="body" />
        </span>
        <span className="flex min-w-0 flex-1 flex-col">
          <Text as="span" variant="body" weight="medium" tone="primary">
            {offer.name}
          </Text>
          {offer.line ? (
            <Text as="span" variant="small" tone="secondary">
              {offer.line}
            </Text>
          ) : null}
        </span>
        <Icon
          icon={ArrowRight01Icon}
          size={16}
          tone="muted"
          className="shrink-0"
        />
      </button>
      <StartOrganizationDialog open={isOpen} onOpenChange={setIsOpen} />
    </li>
  );
}
