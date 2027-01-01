"use client";

import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import {
  CheckmarkCircle02Icon,
  Loading03Icon,
} from "@hugeicons/core-free-icons";
import Image from "next/image";

interface Props {
  name: string;
  logoSrc: string;
  state: "available" | "connected" | "coming-soon";
  isBusy?: boolean;
  /** Why it can't be connected, if so. */
  offReason?: string | null;
  onClick?: () => void;
}

const FRAME =
  "flex h-44 w-full min-w-0 flex-col items-center gap-3 rounded-2xl border bg-surface px-3 py-4 text-center";

// One subscription the experts could run on. Available ones are a button
// that starts the sign-in; connected and coming-soon ones just say so.
export function ProviderBox({
  name,
  logoSrc,
  state,
  isBusy = false,
  offReason = null,
  onClick,
}: Props) {
  const body = (
    <>
      <span className="relative flex h-12 w-12 shrink-0 items-center justify-center">
        <Image
          src={logoSrc}
          alt=""
          width={48}
          height={48}
          className={cn(
            "h-12 w-12 rounded-xl object-contain",
            state === "coming-soon" && "opacity-50",
          )}
        />
        {isBusy && (
          <span className="absolute -right-1 -bottom-1 rounded-full bg-surface">
            <Icon
              icon={Loading03Icon}
              size={20}
              tone="muted"
              spin
              className="block"
            />
          </span>
        )}
      </span>
      <span className="flex w-full flex-col items-center gap-1">
        <Text
          variant="body"
          weight="medium"
          as="span"
          tone={state === "coming-soon" ? "muted" : "base"}
          className="flex min-h-11 items-center justify-center"
        >
          {name}
        </Text>
        {state === "connected" && (
          <span className="inline-flex items-center gap-1 rounded-lg bg-success-surface px-2 py-0.5 text-body-sm leading-5 font-medium text-success-foreground">
            <Icon icon={CheckmarkCircle02Icon} size={13} />
            Connected
          </span>
        )}
        {state === "coming-soon" && (
          <span className="inline-flex items-center rounded-lg bg-surface-hover px-2 py-0.5 text-body-sm leading-5 font-medium text-foreground-tertiary">
            Coming soon
          </span>
        )}
      </span>
    </>
  );

  if (state !== "available") {
    return (
      <div
        className={cn(
          FRAME,
          state === "coming-soon"
            ? "border-dashed border-border-base"
            : "border-border-base",
        )}
      >
        {body}
      </div>
    );
  }

  return (
    <ReadOnlyReasonTooltip reason={offReason}>
      <button
        type="button"
        onClick={onClick}
        aria-busy={isBusy}
        disabled={isBusy || offReason !== null}
        className={cn(
          FRAME,
          "border-border-base transition-colors hover:border-border-strong hover:bg-surface-muted",
          "focus-visible:ring-2 focus-visible:ring-brand focus-visible:outline-none",
          isBusy && "cursor-progress",
          offReason && "pointer-events-none opacity-50",
        )}
      >
        {body}
      </button>
    </ReadOnlyReasonTooltip>
  );
}
