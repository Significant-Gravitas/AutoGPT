"use client";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Button } from "@/components/atoms/Button/Button";
import { CreateExpertDialog } from "@/components/organisms/CreateExpertDialog/CreateExpertDialog";
import { useTrackFunnelViewOnce } from "@/services/experts/use-track-funnel-view-once";
import { useState } from "react";
import { SectionHeader } from "../SectionHeader";
import { ExpertCard } from "./components/ExpertCard";
import { useExpertsSection } from "./useExpertsSection";

interface Props {
  category?: string | null;
}

export function ExpertsSection({ category }: Props) {
  const { isLoggedIn, templates, hiredTemplateIds, isLoading, isError } =
    useExpertsSection({ category });
  const [isCreateOpen, setIsCreateOpen] = useState(false);

  useTrackFunnelViewOnce(
    "experts_section_viewed",
    !isLoading && !isError && templates.length > 0,
  );

  const isShelfEmpty = isError || (!isLoading && templates.length === 0);
  // Under a category filter an empty shelf means "no experts in this
  // category", so the whole section goes rather than inviting a raise.
  // Only on a successful empty response: a failed request is not an answer
  // about the category, and still deserves the fallback below.
  // Raising an expert needs no roster templates, so the second door
  // stays open even when the template list is empty or failed to load.
  // It needs an account, though, so visitors get nothing here.
  const isHidden = isShelfEmpty && ((!isError && category) || !isLoggedIn);

  return (
    <>
      {isHidden ? null : (
        <section id="experts" className="mb-20 scroll-mt-24">
          {isShelfEmpty ? (
            <Button
              variant="secondary"
              size="small"
              onClick={() => setIsCreateOpen(true)}
            >
              Create an Expert
            </Button>
          ) : (
            <>
              <SectionHeader
                title="Meet the AI Experts"
                subtitle="Hire a ready-made specialist — competent on day one, working for you in minutes."
                actions={
                  isLoggedIn ? (
                    <div className="flex items-center gap-2">
                      <Button
                        as="NextLink"
                        href="/team"
                        variant="secondary"
                        size="small"
                      >
                        View your team
                      </Button>
                      <Button
                        variant="primary"
                        size="small"
                        onClick={() => setIsCreateOpen(true)}
                      >
                        Create an Expert
                      </Button>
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
            </>
          )}
        </section>
      )}
      {/* One dialog outside the branches above, so the shelf finishing its
          load, empty or failed, never closes a form someone is filling in. */}
      {isLoggedIn ? (
        <CreateExpertDialog
          open={isCreateOpen}
          onClose={() => setIsCreateOpen(false)}
        />
      ) : null}
    </>
  );
}
