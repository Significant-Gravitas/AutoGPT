"use client";

import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import Link from "next/link";
import type { ReactNode } from "react";
import { Icon } from "@/components/atoms/Icon/Icon";
import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { StackSection } from "../../../WorkspaceFileCards/components/StackSection";

// A profile is a digest: a section shows its first few rows and sends the
// rest to the expert's full page.
export const PROFILE_SECTION_LIMIT = 4;

const ROW_CLASS =
  "flex w-full min-w-0 items-center gap-3 rounded-lg px-2.5 py-2 transition-colors duration-fast ease-out hover:bg-surface-hover/70 focus-within:bg-surface-hover/70 focus-visible:outline-none";

interface Props {
  title: string;
  total: number;
  /** Opens the full list when the section holds more than it shows. */
  onSeeAll: () => void;
  emptyMessage: string;
  children: ReactNode;
}

export function ProfileSection({
  title,
  total,
  onSeeAll,
  emptyMessage,
  children,
}: Props) {
  return (
    <StackSection title={title} count={total || undefined}>
      {total === 0 ? (
        <Text variant="small" tone="muted" className="px-2.5 py-2">
          {emptyMessage}
        </Text>
      ) : (
        <div className="flex flex-col">{children}</div>
      )}
      {total > PROFILE_SECTION_LIMIT && (
        // Laid out like the rows above it, so its label lines up with theirs.
        <button
          type="button"
          onClick={onSeeAll}
          className={cn(ROW_CLASS, "text-left")}
        >
          <span className="flex size-8 shrink-0 items-center justify-center">
            <Icon icon={ArrowRight01Icon} size={16} tone="muted" />
          </span>
          <Text as="span" variant="body" tone="secondary">
            See all {total}
          </Text>
        </button>
      )}
    </StackSection>
  );
}

interface RowProps {
  icon: IconSvgElement;
  title: string;
  detail?: string | null;
  href: string;
  /** A control at the row's end. */
  action?: ReactNode;
}

/** One workflow or schedule: an icon tile, its name and a line about it. The
 *  name leads to it on the expert's page. */
export function ProfileRow({ icon, title, detail, href, action }: RowProps) {
  return (
    <div className={ROW_CLASS}>
      <Link
        href={href}
        className="flex min-w-0 flex-1 items-center gap-3 focus-visible:outline-none"
      >
        <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-surface-hover">
          <Icon icon={icon} size={16} tone="secondary" />
        </span>
        <span className="flex min-w-0 flex-1 flex-col">
          <OverflowText
            value={title}
            variant="body"
            tone="primary"
            overflow="fade"
          />
          {detail && (
            <OverflowText
              value={detail}
              variant="body"
              tone="muted"
              overflow="fade"
            />
          )}
        </span>
      </Link>
      {action && <span className="flex shrink-0 items-center">{action}</span>}
    </div>
  );
}
