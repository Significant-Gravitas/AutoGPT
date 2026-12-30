import { useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { useCompany } from "@/services/org-team/useCompany";
import { useCompanyMember } from "@/services/org-team/useCompanyMember";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";
import { useState } from "react";
import { useTeamSection } from "./components/TeamSection/useTeamSection";

/** More experts than this get a search on a phone. */
const MOST_WITHOUT_SEARCH = 8;

interface Args {
  hiredCount: number;
  /** The roster has answered. */
  isLoaded: boolean;
}

/** What a company changes about the page: whose the experts are, rows on a
 *  phone, and what its plan still allows. */
export function useCompanyExperts({ hiredCount, isLoaded }: Args) {
  const company = useCompany();
  const { member, isLoading: isRoleLoading } = useCompanyMember(
    company?.id ?? null,
  );
  const { isReadOnly } = useOrgPlanStatus();
  const breakpoint = useBreakpoint();
  const isPhone = breakpoint === "base" || breakpoint === "sm";
  const isRows = company !== null && isPhone;
  const [isSearchOpen, setIsSearchOpen] = useState(false);
  const teamSection = useTeamSection(company);
  const expertCount = hiredCount + teamSection.experts.length;
  const canSearchRows = isRows && expertCount > MOST_WITHOUT_SEARCH;

  return {
    company,
    teamSection,
    // Only the owner can't leave. Whoever's role can't be read is warned.
    ownSentence: isRoleLoading
      ? null
      : company && !member?.is_owner
        ? `Only you can use these. They are deleted if you leave ${company.name}.`
        : "Only you can use these.",
    isReadOnly,
    isRows,
    isSearchShown: isRows
      ? canSearchRows && isSearchOpen
      : !company || !isLoaded || expertCount > 0,
    searchToggle: canSearchRows
      ? {
          isOpen: isSearchOpen,
          onToggle: () => setIsSearchOpen(!isSearchOpen),
        }
      : undefined,
  };
}
