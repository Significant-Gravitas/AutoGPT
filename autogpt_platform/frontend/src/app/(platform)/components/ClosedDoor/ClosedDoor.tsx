import type { IconSvgElement } from "@hugeicons/react";
import type { ReactNode } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";

const BLOCK_CLASS =
  "mx-auto flex w-full max-w-[30rem] flex-col items-center gap-5 px-4 py-10 text-center md:pt-24";

interface Props {
  /** "div" on a page that already has its main part, as Settings has. */
  as?: "main" | "div";
  icon: IconSvgElement;
  title: ReactNode;
  sentence: ReactNode;
  action: ReactNode;
  /** The small line at the end: whom the page speaks to, and a way on. */
  foot?: ReactNode;
}

/** What stands in for a page that can't open here: why, and what to do. */
export function ClosedDoor({
  as: Block = "main",
  icon,
  title,
  sentence,
  action,
  foot,
}: Props) {
  return (
    <Block className={BLOCK_CLASS}>
      <span className="flex size-12 items-center justify-center rounded-2xl border border-border-base bg-surface shadow-sm">
        <Icon icon={icon} size={22} tone="secondary" />
      </span>
      <div className="flex w-full flex-col gap-1.5">
        <Text variant="h4" as="h1" className="text-balance break-words">
          {title}
        </Text>
        <Text variant="body" tone="secondary" className="text-pretty">
          {sentence}
        </Text>
      </div>
      {action}
      {foot ? (
        <div className="flex w-full flex-wrap items-baseline justify-center gap-x-2 gap-y-1 border-t border-separator pt-4">
          {foot}
        </div>
      ) : null}
    </Block>
  );
}

interface SkeletonProps {
  /** What is being looked for, for a screen reader. */
  label: string;
}

export function ClosedDoorSkeleton({ label }: SkeletonProps) {
  return (
    <main className={BLOCK_CLASS} role="status" aria-label={label}>
      <Skeleton className="size-12 rounded-2xl" />
      <div className="flex w-full flex-col items-center gap-2">
        <Skeleton className="h-6 w-56" />
        <Skeleton className="h-4 w-72 max-w-full" />
      </div>
    </main>
  );
}
