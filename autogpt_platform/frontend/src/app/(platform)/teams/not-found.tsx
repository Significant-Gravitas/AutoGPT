import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";
import { Text } from "@/components/atoms/Text/Text";

// Next's own page for this names the tab after the error, and these pages'
// layout gives Next no title to put over it.
export default function TeamsNotFound() {
  return (
    <main className="flex min-h-96 flex-col items-center justify-center gap-1 px-6 text-center">
      <OrganizationTabTitle page="All teams" />
      <Text variant="h3" as="h1">
        404
      </Text>
      <Text variant="body" tone="secondary">
        This page could not be found.
      </Text>
    </main>
  );
}
