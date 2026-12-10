"use client";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { integrationIconSrc } from "@/components/molecules/IntegrationLogo/helpers";
import { cn } from "@/lib/utils";
import { Add01Icon, CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import Image from "next/image";
import { useState } from "react";

import type { ConnectableProvider } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/helpers";

interface Props {
  provider: ConnectableProvider;
  onSelect: (id: string) => void;
  isConnected?: boolean;
  /** Second line, used by the recommended list to show the model's reason. */
  description?: string | null;
  className?: string;
}

// The welcome dialog's provider card: compact (two per row), name plus an
// optional one-line reason, with a Connected state once credentials exist
// for the provider.
export function ConnectProviderRow({
  provider,
  onSelect,
  isConnected,
  description,
  className,
}: Props) {
  const src = integrationIconSrc(provider.iconId ?? provider.id);
  const [brokenSrc, setBrokenSrc] = useState<string | null>(null);
  const broken = !src || brokenSrc === src;

  return (
    <button
      type="button"
      onClick={() => onSelect(provider.id)}
      className={cn(
        "group flex h-14 w-full items-center gap-2.5 rounded-md border border-border-base bg-surface px-3 text-left transition-colors hover:bg-surface-muted focus-visible:ring-1 focus-visible:ring-action-hover focus-visible:outline-none active:bg-surface-hover",
        className,
      )}
    >
      {broken ? (
        <div
          aria-hidden
          className="flex size-7 shrink-0 items-center justify-center rounded-md bg-surface-hover text-caption leading-inherit font-semibold text-foreground-secondary uppercase"
        >
          {provider.name?.charAt(0) ?? provider.id.charAt(0)}
        </div>
      ) : (
        <Image
          src={src}
          alt=""
          width={28}
          height={28}
          loading="lazy"
          className="size-7 shrink-0 object-contain"
          onError={() => setBrokenSrc(src)}
        />
      )}
      <span className="flex min-w-0 flex-1 flex-col">
        <span className="flex min-w-0 items-center gap-1.5">
          <Text
            tone="emphasis"
            variant="body"
            weight="medium"
            as="span"
            className="truncate"
          >
            {provider.name}
          </Text>
          {/* Connected mark beside the title — the + stays because a
              provider can hold multiple credentials. */}
          {isConnected && (
            <Icon
              icon={CheckmarkCircle02Icon}
              size={15}
              tone="success"
              className="shrink-0"
            />
          )}
        </span>
        {description && (
          <Text
            variant="small"
            leading="4"
            as="span"
            tone="muted"
            className="truncate"
          >
            {description}
          </Text>
        )}
      </span>
      <span
        aria-hidden
        className="flex size-6 shrink-0 items-center justify-center rounded-md bg-surface-hover text-foreground-tertiary transition-colors group-hover:bg-surface-active group-hover:text-foreground-body"
      >
        <Icon icon={Add01Icon} size={14} />
      </span>
    </button>
  );
}
