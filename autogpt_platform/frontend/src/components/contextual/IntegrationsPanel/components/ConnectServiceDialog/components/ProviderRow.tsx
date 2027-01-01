"use client";

import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { hasPresetServerURL, type ConnectableProvider } from "../helpers";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Badge } from "@/components/atoms/Badge/Badge";
import { ProviderLogo } from "./ProviderLogo";

interface Props {
  provider: ConnectableProvider;
  /** Why it can't be connected, if so. */
  offReason?: string | null;
  onSelect: (id: string) => void;
}

export function ProviderRow({ provider, offReason = null, onSelect }: Props) {
  return (
    <ReadOnlyReasonTooltip reason={offReason}>
      <button
        type="button"
        disabled={offReason !== null}
        onClick={() => onSelect(provider.id)}
        className="group flex min-h-20 w-full items-center gap-3 rounded-xl border border-border-base bg-surface px-3.5 py-2.5 text-left transition-colors hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-brand focus-visible:outline-none active:bg-surface-hover disabled:pointer-events-none disabled:opacity-50"
      >
        <ProviderLogo provider={provider} size="md" />
        <span className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="flex flex-wrap items-center gap-x-2 gap-y-1 text-body leading-5.5 font-medium text-foreground-emphasis">
            <span>{provider.name}</span>
            {provider.mcpServer && !hasPresetServerURL(provider.mcpServer) && (
              <Badge variant="warning" size="small">
                Setup required
              </Badge>
            )}
          </span>
          <span className="truncate text-caption leading-5 text-foreground-tertiary">
            {provider.description ?? provider.id}
          </span>
        </span>
        <span
          aria-hidden
          className="flex size-7 shrink-0 items-center justify-center rounded-lg bg-fill-bold text-foreground-inverse transition-transform group-hover:bg-action group-active:scale-[0.96]"
        >
          <Icon icon={PlusSignIcon} size={18} />
        </span>
      </button>
    </ReadOnlyReasonTooltip>
  );
}
