import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { getMemberLine } from "../../teamHelpers";
import type { HomeTeamMemberView } from "../../types";
import { ExpertFace } from "../ExpertByline/ExpertByline";
import { revealCell } from "./helpers";

interface Props {
  member: HomeTeamMemberView;
  onOpen: (from: HTMLElement) => void;
}

// The ring is drawn inside the cell: below 580 px the row scrolls, and a
// scroller clips anything drawn outside its children. The end scroll margin
// is the fade's width, so a cell scrolled into view clears it.
export const TEAM_CELL_CLASS =
  "flex w-[6.5rem] min-w-0 shrink-0 snap-start scroll-me-14 flex-col items-start gap-0.5 rounded-2xl p-2.5 text-left transition-colors duration-fast hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-inset focus-visible:outline-none motion-reduce:transition-none @min-[580px]:w-full";

/** One teammate: face, name and the one line that says where they are. */
export function TeamMemberButton({ member, onOpen }: Props) {
  const line = getMemberLine(member);
  const needsYou = member.state === "needs_you";
  const hasNews = member.state === "new_result" || member.state === "working";
  return (
    <button
      type="button"
      onClick={(event) => onOpen(event.currentTarget)}
      onFocus={revealCell}
      aria-label={`${member.expert.name}, ${line}`}
      className={TEAM_CELL_CLASS}
    >
      <span className="relative mb-1.5 inline-flex">
        <ExpertFace expert={member.expert} size={44} />
        {needsYou || hasNews ? (
          <span
            aria-hidden
            data-testid="team-dot"
            data-state={member.state}
            className={cn(
              "absolute right-0 bottom-0.5 size-2 rounded-full ring-2 ring-surface",
              needsYou ? "bg-warning" : "bg-info",
            )}
          />
        ) : null}
      </span>
      <Text
        as="span"
        variant="body"
        weight="medium"
        tone="primary"
        className="max-w-full truncate"
      >
        {member.expert.name}
      </Text>
      <Text
        as="span"
        variant="body-sm"
        weight={needsYou ? "medium" : undefined}
        tone={needsYou ? "warning" : "secondary"}
        className="line-clamp-2 max-w-full break-words"
      >
        {line}
      </Text>
    </button>
  );
}
