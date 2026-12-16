"use client";

import { mailProviderLabel } from "@/app/(platform)/copilot/components/ConnectToolsDialog/helpers";
import type { DetectedToolView } from "@/app/api/__generated__/models/detectedToolView";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { integrationIconSrc } from "@/components/molecules/IntegrationLogo/helpers";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import Image from "next/image";
import { useState } from "react";

interface Props {
  tools: DetectedToolView[];
  mailProvider: string | null;
  onDismiss?: (slug: string) => void;
}

export function DetectedToolsChips({ tools, mailProvider, onDismiss }: Props) {
  if (tools.length === 0) return null;

  const sourceLabel = mailProviderLabel(mailProvider);

  return (
    <div
      data-testid="detected-tools-chips"
      className="flex flex-col gap-1.5 pt-0.5"
    >
      <Text variant="small" tone="muted">
        {`Spotted in your ${sourceLabel}`}
      </Text>
      <ul
        aria-label={`Tools spotted in your ${sourceLabel}`}
        className="flex flex-wrap gap-1.5"
      >
        {tools.map((tool) => (
          <li key={tool.slug}>
            <DetectedToolChip tool={tool} onDismiss={onDismiss} />
          </li>
        ))}
      </ul>
    </div>
  );
}

function DetectedToolChip({
  tool,
  onDismiss,
}: {
  tool: DetectedToolView;
  onDismiss?: (slug: string) => void;
}) {
  const src = integrationIconSrc(tool.provider_id ?? tool.slug);
  const [brokenSrc, setBrokenSrc] = useState<string | null>(null);
  const broken = !src || brokenSrc === src;

  return (
    <span className="inline-flex h-6 items-center gap-1 rounded-pill border border-border-base bg-surface px-2 text-caption text-foreground-secondary">
      {broken ? (
        <span
          aria-hidden
          className="flex size-3.5 shrink-0 items-center justify-center rounded-sm bg-surface-hover text-tiny font-semibold text-foreground-secondary uppercase"
        >
          {tool.display_name.charAt(0)}
        </span>
      ) : (
        <Image
          src={src}
          alt=""
          width={14}
          height={14}
          loading="lazy"
          className="size-3.5 shrink-0 object-contain"
          onError={() => setBrokenSrc(src)}
        />
      )}
      <span className="max-w-[8rem] truncate">{tool.display_name}</span>
      {onDismiss && (
        <button
          type="button"
          onClick={() => onDismiss(tool.slug)}
          aria-label={`Remove ${tool.display_name}`}
          className="-mr-0.5 inline-flex size-4 items-center justify-center rounded-full text-foreground-subtle transition-colors hover:bg-surface-hover hover:text-foreground-strong focus-visible:ring-1 focus-visible:ring-action-hover focus-visible:outline-none"
        >
          <Icon icon={Cancel01Icon} size={10} />
        </button>
      )}
    </span>
  );
}
