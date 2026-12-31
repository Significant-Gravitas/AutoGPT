"use client";

import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useExpertsLabels } from "@/services/experts/experts-label";

/** Gone, never there, or not this person's to see: it doesn't say which. */
export default function TeamExpertNotFound() {
  const labels = useExpertsLabels();
  return (
    <div className="mx-auto flex w-full max-w-[1180px] flex-col px-4 pt-6 pb-16 sm:px-8 md:px-12">
      <OrganizationTabTitle page="Experts" />
      <section className="flex flex-col items-start gap-3 rounded-2xl border border-separator bg-surface p-6">
        <Text variant="h4" as="h1">
          Expert not found
        </Text>
        <Button as="NextLink" href="/experts" variant="secondary" size="small">
          Back to {labels.name}
        </Button>
      </section>
    </div>
  );
}
