"use client";

import {
  FavouriteIcon,
  Menu01Icon,
  WorkflowSquare10Icon,
} from "@hugeicons/core-free-icons";
import { useQueryState } from "nuqs";
import { useEffect, useState } from "react";

import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { isTeamOrgActive, useOrgTeamStore } from "@/services/org-team/store";

import { COMPANY_WIDE_TAB, type LibraryTab, TAB_PARAM } from "./types";

const TABS: LibraryTab[] = [
  { id: "all", title: "All", icon: Menu01Icon },
  { id: "favorites", title: "Favorites", icon: FavouriteIcon },
];
const COMPANY_TABS: LibraryTab[] = [
  ...TABS,
  { id: COMPANY_WIDE_TAB, title: "Company-wide", icon: WorkflowSquare10Icon },
];

/** The Workflows page's tabs. Company-wide is in the address too, so that All
 *  teams can link to it; only a company has it. */
export function useLibraryTabs() {
  const [address, setAddress] = useQueryState(TAB_PARAM);
  const isLinked = address === COMPANY_WIDE_TAB;
  const [picked, setPicked] = useState(isLinked ? COMPANY_WIDE_TAB : "all");
  const [isFromLink, setIsFromLink] = useState(isLinked);
  const isTeamOrg = useOrgTeamStore(isTeamOrgActive);
  const isCompany = useGetFlag(Flag.SHOW_ORG_SETTINGS) && isTeamOrg;

  // A link can bring the tab, and another take it away: the sidebar's to this
  // page. Favorites isn't in the address, so that leaves it alone.
  useEffect(() => {
    setPicked((tab) => {
      if (isLinked) return COMPANY_WIDE_TAB;
      return tab === COMPANY_WIDE_TAB ? "all" : tab;
    });
  }, [isLinked]);

  return {
    tabs: isCompany ? COMPANY_TABS : TABS,
    activeTab: picked === COMPANY_WIDE_TAB && !isCompany ? "all" : picked,
    // Opened on Company-wide, and no tab pressed since.
    isFromLink,
    setActiveTab: (tab: string) => {
      setIsFromLink(false);
      setPicked(tab);
      void setAddress(tab === COMPANY_WIDE_TAB ? tab : null);
    },
  };
}
