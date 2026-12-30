"use client";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Icon } from "@/components/atoms/Icon/Icon";
import type { ReactNode } from "react";

interface Props {
  onConnect: () => void;
  withTitle?: boolean;
  /** Why nothing can be connected now; null while it can. */
  offReason?: string | null;
  children?: ReactNode;
}

export function IntegrationsHeader({
  onConnect,
  withTitle = true,
  offReason = null,
  children,
}: Props) {
  return (
    <div className="flex flex-col items-start gap-4 pb-6 pl-4 sm:flex-row sm:items-start sm:justify-between">
      <div className="flex min-w-0 flex-col">
        {withTitle && (
          <Text variant="h4" as="h1" leading="7">
            Integrations
          </Text>
        )}
        <Text variant="body" tone="body" className="mt-4 max-w-[600px]">
          Connect AI subscriptions to power your experts, and third-party tools
          for them to use.
        </Text>
        {children}
      </div>

      <div className="sm:hidden">
        <ReadOnlyReasonTooltip reason={offReason}>
          <Button
            variant="primary"
            size="small"
            leftIcon={<Icon icon={PlusSignIcon} size={16} />}
            disabled={offReason !== null}
            onClick={onConnect}
          >
            Connect Service
          </Button>
        </ReadOnlyReasonTooltip>
      </div>
      <div className="hidden sm:block">
        <ReadOnlyReasonTooltip reason={offReason}>
          <Button
            variant="primary"
            size="large"
            leftIcon={<Icon icon={PlusSignIcon} size={20} />}
            disabled={offReason !== null}
            onClick={onConnect}
          >
            Connect Service
          </Button>
        </ReadOnlyReasonTooltip>
      </div>
    </div>
  );
}
