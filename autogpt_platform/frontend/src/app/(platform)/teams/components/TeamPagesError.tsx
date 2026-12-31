import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { useAskForOrganizations } from "@/services/org-team/useAskForOrganizations";

/** Without knowing whether organizations are on, and which ones the person is
 *  in, no team page can say where they are. */
export function TeamPagesError() {
  const askAgain = useAskForOrganizations();

  return (
    <main className="mx-auto w-full max-w-[1180px] px-4 py-6 sm:px-8 md:px-12">
      <OrganizationTabTitle page="All teams" otherwise="Teams" />
      <ErrorCard
        context="organizations"
        responseError={{ message: "Couldn't load your organizations." }}
        onRetry={askAgain}
      />
    </main>
  );
}
