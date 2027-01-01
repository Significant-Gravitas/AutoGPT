"use client";
import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

interface Props {
  onConnect: () => void;
  withTitle?: boolean;
  /** Why nothing can be connected, if so. */
  offReason?: string | null;
}

export function IntegrationsHeader({
  onConnect,
  withTitle = true,
  offReason = null,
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
        <PlanLine place="connect" className="mt-3 max-w-[600px]" />
      </div>

      <ReadOnlyReasonTooltip reason={offReason}>
        <div>
          <Button
            variant="primary"
            size="small"
            leftIcon={<Icon icon={PlusSignIcon} size={16} />}
            disabled={offReason !== null}
            onClick={onConnect}
            className="sm:hidden"
          >
            Connect Service
          </Button>
          <Button
            variant="primary"
            size="large"
            leftIcon={<Icon icon={PlusSignIcon} size={20} />}
            disabled={offReason !== null}
            onClick={onConnect}
            className="hidden sm:inline-flex"
          >
            Connect Service
          </Button>
        </div>
      </ReadOnlyReasonTooltip>
    </div>
  );
}
