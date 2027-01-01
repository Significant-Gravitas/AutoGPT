import { useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useCompany } from "@/services/org-team/useCompany";
import { useCompanyMember } from "@/services/org-team/useCompanyMember";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { useState } from "react";
import { useChatWork } from "../components/PlanLine/useChatWork";
import { describeOwn } from "./own-sentence";
import { useTeamSection } from "./components/TeamSection/useTeamSection";

/** More experts than this get a search on a phone. */
const MOST_WITHOUT_SEARCH = 8;

interface Args {
  hiredCount: number;
  /** The roster hasn't answered yet. */
  isLoading: boolean;
}

/** What a company changes about the page: whose the experts are, rows on a
 *  phone, and what its plan still allows. */
export function useCompanyExperts({ hiredCount, isLoading }: Args) {
  const company = useCompany();
  const { member, isLoading: isRoleLoading } = useCompanyMember(
    company?.id ?? null,
  );
  const allTeams = useOrgTeamStore((state) => state.teams);
  const areTeamsLoaded = useOrgTeamStore((state) => state.isLoaded);
  const { offReason } = useOrgWork();
  const { offReason: chatOffReason } = useChatWork(undefined, {
    startsOnSaved: true,
  });
  const breakpoint = useBreakpoint();
  const isPhone = breakpoint === "base" || breakpoint === "sm";
  const isRows = company !== null && isPhone;
  const [isSearchOpen, setIsSearchOpen] = useState(false);
  const teamSection = useTeamSection(company);
  const expertCount = hiredCount + teamSection.experts.length;
  // An open search keeps its button, also once it's needed no more.
  const canSearchRows =
    isRows && (isSearchOpen || expertCount > MOST_WITHOUT_SEARCH);

  return {
    company,
    teamSection,
    // Said once both are known: a person's role and their teams.
    ownSentence:
      company && !isRoleLoading && areTeamsLoaded
        ? describeOwn({
            company,
            teams: allTeams.filter(({ orgId }) => orgId === company.id),
            isOwner: member?.is_owner ?? null,
          })
        : null,
    // Why work is off here, and chats: an organization whose plan has stopped.
    offReason,
    chatOffReason,
    isRows,
    isSearchShown: isRows
      ? canSearchRows && isSearchOpen
      : !company || isLoading || expertCount > 0,
    searchToggle: canSearchRows
      ? {
          isOpen: isSearchOpen,
          onToggle: () => setIsSearchOpen(!isSearchOpen),
        }
      : undefined,
  };
}
