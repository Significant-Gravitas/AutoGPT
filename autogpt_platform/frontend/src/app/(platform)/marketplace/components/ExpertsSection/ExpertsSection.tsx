"use client";

import { PlanLinkButton } from "@/app/(platform)/experts/components/PlanLinkButton";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Button } from "@/components/atoms/Button/Button";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { useTrackFunnelViewOnce } from "@/services/experts/use-track-funnel-view-once";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { SectionHeader } from "../SectionHeader";
import { ExpertCard } from "./components/ExpertCard";
import { useExpertsSection } from "./useExpertsSection";

const RAISE_HREF = "/raise";

interface Props {
  category?: string | null;
}

export function ExpertsSection({ category }: Props) {
  const { isLoggedIn, templates, hiredTemplateIds, isLoading, isError } =
    useExpertsSection({ category });
  const labels = useExpertsLabels();
  const { offReason } = useOrgWork();

  useTrackFunnelViewOnce(
    "experts_section_viewed",
    !isLoading && !isError && templates.length > 0,
  );

  if (isError || (!isLoading && templates.length === 0)) {
    // Under a category filter an empty shelf means "no experts in this
    // category", so the whole section goes rather than inviting a raise.
    // Only on a successful empty response: a failed request is not an answer
    // about the category, and still deserves the fallback below.
    if (!isError && category) return null;
    // Raising an expert needs no roster templates, so the second door
    // stays open even when the template list is empty or failed to load.
    // It needs an account, though, so visitors get nothing here.
    if (!isLoggedIn) return null;
    return (
      <section id="experts" className="mb-20 scroll-mt-24">
        <PlanLinkButton
          href={RAISE_HREF}
          variant="secondary"
          offReason={offReason}
        >
          {labels.createExpert}
        </PlanLinkButton>
      </section>
    );
  }

  return (
    <section id="experts" className="mb-20 scroll-mt-24">
      <SectionHeader
        title={labels.meetTitle}
        subtitle={labels.meetLine}
        actions={
          isLoggedIn ? (
            <div className="flex items-center gap-2">
              <Button
                as="NextLink"
                href="/experts"
                variant="secondary"
                size="small"
              >
                {labels.seeAll}
              </Button>
              <PlanLinkButton
                href={RAISE_HREF}
                variant="primary"
                offReason={offReason}
              >
                {labels.createExpert}
              </PlanLinkButton>
            </div>
          ) : undefined
        }
      />
      {isLoading ? (
        <div className="grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-3">
          {[0, 1, 2].map((i) => (
            <Skeleton key={i} className="h-52 w-full rounded-2xl" />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-3">
          {templates.map((template) => (
            <ExpertCard
              key={template.id}
              expert={template}
              category={category}
              isHired={hiredTemplateIds.has(template.id)}
            />
          ))}
        </div>
      )}
    </section>
  );
}
