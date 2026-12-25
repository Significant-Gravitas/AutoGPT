import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

/** A team the server won't show this person: private and theirs to see, or
 *  gone. */
export function TeamUnavailable() {
  return (
    <section className="flex flex-col items-start gap-3 rounded-lg border border-separator bg-surface p-6">
      <Text variant="h4" as="h1">
        This team isn&apos;t available to you
      </Text>
      <Text variant="body" tone="secondary">
        It may be a private team you aren&apos;t in, or it may have been
        deleted.
      </Text>
      <Button as="NextLink" href="/teams" variant="secondary" size="small">
        All teams
      </Button>
    </section>
  );
}
