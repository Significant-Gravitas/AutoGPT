import { PlusSignIcon } from "@hugeicons/core-free-icons";
import NextLink from "next/link";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { MARKETPLACE_EXPERTS_HREF } from "@/lib/constants";
import { expertKey } from "../../helpers";
import { getTeamSummary, sortTeam } from "../../teamHelpers";
import type { HomeTaskExpertView, HomeTeamMemberView } from "../../types";
import { HomeSection } from "../HomeSection/HomeSection";
import { revealCell } from "./helpers";
import { TEAM_CELL_CLASS, TeamMemberButton } from "./TeamMemberButton";
import { useTeamScroll } from "./useTeamScroll";

const ROOM_FOR_ADD = 6;
// From 580 px of Home the row shares the width, up to a cell's natural
// size, so two teammates sit left and six fill the row.
const CELL_ITEM_CLASS =
  "flex min-w-0 shrink-0 @min-[580px]:max-w-40 @min-[580px]:min-w-24 @min-[580px]:flex-1 @min-[580px]:basis-0";

interface Props {
  team: HomeTeamMemberView[];
  /** Handed the cell pressed, so focus can go back to it. */
  onOpenMember: (expert: HomeTaskExpertView, from: HTMLElement) => void;
}

/** "Your team": everyone's face with one state line, needs-you first. */
export function TeamRow({ team, onOpenMember }: Props) {
  const { ref: listRef, hasMore } = useTeamScroll(team.length);
  return (
    <HomeSection title="Your team" count={getTeamSummary(team)}>
      <div className="group/team relative -mx-2 -mt-2">
        <ul
          ref={listRef}
          className="flex snap-x gap-0.5 overflow-x-auto pb-1 @min-[580px]:flex-wrap @min-[580px]:overflow-visible"
        >
          {sortTeam(team).map((member) => (
            <li key={expertKey(member.expert)} className={CELL_ITEM_CLASS}>
              <TeamMemberButton
                member={member}
                onOpen={(from) => onOpenMember(member.expert, from)}
              />
            </li>
          ))}
          {team.length < ROOM_FOR_ADD ? (
            <li className={CELL_ITEM_CLASS}>
              <NextLink
                href={MARKETPLACE_EXPERTS_HREF}
                onFocus={revealCell}
                className={TEAM_CELL_CLASS}
              >
                <span className="mb-1.5 grid size-11 place-items-center rounded-full border border-dashed border-border-strong">
                  <Icon
                    icon={PlusSignIcon}
                    size={18}
                    tone="muted"
                    aria-hidden
                  />
                </span>
                <Text as="span" variant="body" weight="medium" tone="secondary">
                  Hire an Expert
                </Text>
                <Text as="span" variant="body-sm" tone="secondary">
                  Opens the hiring list
                </Text>
              </NextLink>
            </li>
          ) : null}
        </ul>
        {/* The fade says there is more to swipe to. While a cell has
            keyboard focus it goes, so it never covers the cell's ring: the
            row snaps to whole cells, so a focused cell can end under it. */}
        {hasMore ? (
          <div
            aria-hidden
            data-testid="team-more"
            className="pointer-events-none absolute inset-y-0 right-0 w-14 bg-gradient-to-l from-canvas to-transparent group-has-[:focus-visible]/team:hidden @min-[580px]:hidden"
          />
        ) : null}
      </div>
    </HomeSection>
  );
}
