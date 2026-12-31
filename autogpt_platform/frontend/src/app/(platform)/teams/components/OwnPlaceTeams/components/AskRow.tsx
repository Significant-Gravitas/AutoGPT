import { ArrowRight01Icon, PlusSignIcon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { CreateOrgDialog } from "@/components/contextual/CreateOrgDialog/CreateOrgDialog";

/** The way into an organization for somebody in none who may make one. */
export function AskRow() {
  const [isCreateOpen, setIsCreateOpen] = useState(false);

  return (
    <li>
      <button
        type="button"
        onClick={() => setIsCreateOpen(true)}
        className="flex w-full items-center gap-3 rounded-2xl p-4 text-left transition-colors outline-none hover:bg-surface-hover focus-visible:ring-1 focus-visible:ring-focus focus-visible:ring-inset"
      >
        <span className="flex size-10 shrink-0 items-center justify-center rounded-full border border-dashed border-border-strong">
          <Icon icon={PlusSignIcon} size={16} tone="body" />
        </span>
        <Text
          as="span"
          variant="body"
          weight="medium"
          tone="primary"
          className="min-w-0 flex-1"
        >
          Create organization
        </Text>
        <Icon
          icon={ArrowRight01Icon}
          size={16}
          tone="muted"
          className="shrink-0"
        />
      </button>
      <CreateOrgDialog open={isCreateOpen} onOpenChange={setIsCreateOpen} />
    </li>
  );
}
