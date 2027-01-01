import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { formatProviderList } from "@/components/contextual/IntegrationsPanel/helpers";
import { PlugSocketIcon } from "@hugeicons/core-free-icons";

interface Props {
  providers: string[];
  /** Why nothing can be connected, if so. */
  offReason: string | null;
  onConnect: () => void;
}

/** Offered after the install has already succeeded, so it reads as the next
 *  thing worth doing rather than something that went wrong. */
export function ConnectStep({ providers, offReason, onConnect }: Props) {
  const services = formatProviderList(providers);

  return (
    <div
      className="mt-6 flex flex-wrap items-center gap-3 rounded-xl border border-border-base bg-surface p-4 text-foreground-tertiary"
      data-testid="skill-connect-step"
    >
      <Icon icon={PlugSocketIcon} size={18} aria-hidden />
      <Text variant="small" tone="secondary">
        Its steps use {services}. Connect when you first need it.
      </Text>
      <div className="ml-auto">
        <ReadOnlyReasonTooltip reason={offReason}>
          <Button
            variant="secondary"
            size="small"
            disabled={offReason !== null}
            onClick={onConnect}
          >
            Connect
          </Button>
        </ReadOnlyReasonTooltip>
      </div>
    </div>
  );
}
