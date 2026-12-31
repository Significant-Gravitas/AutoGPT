import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";
import { useIsChatSession } from "../../useIsChatSession";
import { useIsHomeScrolled } from "./useIsHomeScrolled";

/** A phone's page says which organization the person is in: only for someone
 *  who has more than their own place, and never over an open chat. */
export function useHasPlaceChip() {
  const { isAlone, active } = useOrganizationPlaces();
  const isChatSession = useIsChatSession();
  return !isAlone && active !== null && !isChatSession;
}

/** Whether the chip is on a phone's screen now. Where it isn't, the account
 *  menu is the way to switch. */
export function useIsPlaceChipShown() {
  const hasPlaceChip = useHasPlaceChip();
  const isHomeScrolled = useIsHomeScrolled(hasPlaceChip);
  return hasPlaceChip && !isHomeScrolled;
}
