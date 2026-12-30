import { Button } from "@/components/atoms/Button/Button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { PublishAgentModal } from "@/components/contextual/PublishAgentModal/PublishAgentModal";
import { OffFrame } from "../OffFrame";
import { usePublishToMarketplace } from "./usePublishToMarketplace";
import { Share01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useBuilderTenantScope } from "@/app/(platform)/build/hooks/useBuilderTenantScope";

interface Props {
  flowID: string | null;
  flowVersion: number | null;
  // Why the server would refuse it now, or null.
  blockedReason?: string | null;
}

export function PublishToMarketplace({
  flowID,
  flowVersion,
  blockedReason = null,
}: Props) {
  const tenantScope = useBuilderTenantScope();
  const { handlePublishToMarketplace, publishState, handleStateChange } =
    usePublishToMarketplace({ flowID, flowVersion });

  const isDisabled = !flowID || flowVersion === null || blockedReason !== null;
  const publishLabel = "Publish to Marketplace";

  return (
    <>
      <Tooltip>
        <TooltipTrigger asChild>
          <OffFrame isOff={blockedReason !== null}>
            <Button
              variant="outline"
              size="icon"
              aria-label={publishLabel}
              withTooltip={false}
              onClick={handlePublishToMarketplace}
              disabled={isDisabled}
            >
              <Icon icon={Share01Icon} className="size-4" />
            </Button>
          </OffFrame>
        </TooltipTrigger>
        <TooltipContent>{blockedReason ?? publishLabel}</TooltipContent>
      </Tooltip>

      <PublishAgentModal
        targetState={publishState}
        onStateChange={handleStateChange}
        preSelectedAgentId={flowID || undefined}
        preSelectedAgentVersion={flowVersion ?? undefined}
        preSelectedOrganizationId={tenantScope.organizationId}
        preSelectedTeamId={tenantScope.teamId}
        showTrigger={false}
      />
    </>
  );
}
