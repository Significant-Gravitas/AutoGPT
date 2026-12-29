import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";

/** A phone's pages say which organization the person is in: only for someone
 *  who has more than their own place. */
export function useHasPlaceChip() {
  const { isAlone, active } = useOrganizationPlaces();
  return !isAlone && active !== null;
}
