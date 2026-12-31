import { Text } from "@/components/atoms/Text/Text";
import type { ReactNode } from "react";
import { SECTION_INSET_CLASS, TEAM_GRID_CLASS } from "../helpers";

interface SectionHeadingProps {
  title: ReactNode;
  /** Left out where it isn't known, or says nothing. */
  count?: number | null;
  /** Who can use these experts. Null while that isn't known; left out where
   *  there is nobody to use. */
  sentence?: string | null;
}

/** Whose experts these are, how many, and a grey line on who can use them. */
export function SectionHeading({
  title,
  count,
  sentence,
}: SectionHeadingProps) {
  return (
    <div className={`flex flex-col gap-0.5 ${SECTION_INSET_CLASS}`}>
      <div className="flex items-center gap-2">
        <Text as="h2" variant="body-md" weight="medium" tone="primary">
          {title}
        </Text>
        {count == null ? null : (
          <Text as="span" variant="small" tone="muted" tabular>
            {count}
          </Text>
        )}
      </div>
      {sentence === undefined ? null : (
        <Text variant="small" tone="muted">
          {sentence ?? "\u00a0"}
        </Text>
      )}
    </div>
  );
}

interface ExpertListProps {
  /** On a phone: one white box of rows in place of cards. */
  isRows: boolean;
  children: ReactNode;
}

export function ExpertList({ isRows, children }: ExpertListProps) {
  if (!isRows) return <div className={TEAM_GRID_CLASS}>{children}</div>;
  return (
    <ul className="divide-y divide-separator rounded-2xl bg-surface smooth-shadow-ring-sm">
      {children}
    </ul>
  );
}
