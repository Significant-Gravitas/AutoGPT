"use client";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { FlowIcon, SparklesIcon } from "@hugeicons/core-free-icons";
import type { AttachmentDraft, AttachmentScope } from "./helpers";

// Workflows are blue and skills purple wherever the two are told apart.
export const KIND_LOOK = {
  workflow: { icon: FlowIcon, tile: "bg-sky/15 text-sky-foreground" },
  skill: { icon: SparklesIcon, tile: "bg-accent-surface text-brand" },
} as const;

const SCOPE = {
  workflows: {
    kind: "workflow",
    title: "Workflows",
    action: "Choose workflows",
  },
  skills: { kind: "skill", title: "Skills", action: "Choose skills" },
} as const;

const SHOWN_NAMES = 2;

interface Props {
  scope: AttachmentScope;
  attachments: AttachmentDraft[];
  onOpen: () => void;
}

export function AttachmentTile({ scope, attachments, onOpen }: Props) {
  const { kind, title, action } = SCOPE[scope];
  const look = KIND_LOOK[kind];
  const shown = attachments.slice(0, SHOWN_NAMES);

  return (
    <button
      type="button"
      aria-label={
        attachments.length > 0
          ? `${action}, ${attachments.length} chosen`
          : action
      }
      onClick={onOpen}
      data-stage-return={scope}
      className="group/tile flex flex-col overflow-hidden rounded-2xl border border-border-base bg-surface-muted text-left transition-colors duration-fast outline-none hover:border-border-strong focus-visible:ring-2 focus-visible:ring-focus"
    >
      <span
        aria-hidden
        className={cn("relative block h-24 overflow-hidden", look.tile)}
      >
        <span className="absolute inset-x-8 top-4 h-24 rotate-3 rounded-xl border border-border-base bg-surface opacity-70" />
        <span className="absolute inset-x-6 top-6 flex h-24 flex-col gap-1.5 rounded-xl border border-border-base bg-surface p-3 shadow-sm transition-transform duration-base ease-out group-hover/tile:-translate-y-1">
          <Icon icon={look.icon} size={16} />
          {shown.length === 0 ? (
            <>
              <span className="h-1.5 w-3/4 rounded-pill bg-fill-subtle" />
              <span className="h-1.5 w-1/2 rounded-pill bg-fill-subtle" />
            </>
          ) : (
            shown.map((attachment) => (
              <Text
                key={`${attachment.source}:${attachment.id}`}
                variant="small"
                tone="secondary"
                as="span"
                className="block truncate"
              >
                {attachment.name}
              </Text>
            ))
          )}
        </span>
      </span>
      <span className="flex items-center justify-between gap-2 px-3 py-2.5">
        <Text variant="body" weight="medium" as="span">
          {title}
        </Text>
        <Text variant="small" tone="muted" as="span" className="shrink-0">
          {attachments.length === 0 ? "Choose" : `${attachments.length} chosen`}
        </Text>
      </span>
    </button>
  );
}
