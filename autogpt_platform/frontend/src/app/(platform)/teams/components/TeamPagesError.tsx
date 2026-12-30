import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { useOrgTeamStore } from "@/services/org-team/store";

/** Without the list of the person's organizations, no team page can say
 *  where they are. */
export function TeamPagesError() {
  const retryLookup = useOrgTeamStore((state) => state.retryLookup);

  return (
    <main className="mx-auto w-full max-w-[1180px] px-4 py-6 sm:px-8 md:px-12">
      <OrganizationTabTitle page="All teams" otherwise="Teams" />
      <ErrorCard
        context="organizations"
        responseError={{ message: "We couldn't load your organizations." }}
        onRetry={retryLookup}
      />
    </main>
  );
}
