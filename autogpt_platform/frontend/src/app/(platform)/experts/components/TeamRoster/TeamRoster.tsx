"use client";

import { Expert } from "@/app/api/__generated__/models/expert";
import { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { Text } from "@/components/atoms/Text/Text";
import { ReactNode } from "react";
import { getAutopilotSummary } from "../../helpers";
import { AutopilotCard } from "../AutopilotCard";
import { ExpertRowSkeleton } from "../ExpertRow/ExpertRowSkeleton";
import { ExpertList } from "../ExpertsSection";
import { ExpertTeamCardSkeleton } from "../ExpertTeamCardSkeleton";
import { OttoRow } from "../OttoRow";

interface Props {
  isLoading: boolean;
  /** They couldn't be loaded, which the page says over the list. */
  isError: boolean;
  experts: Expert[];
  /** Experts left after the page's search and filter. */
  visibleExperts: Expert[];
  isNarrowed: boolean;
  /** A team's experts stand under these, or are on their way. */
  isTeamShown: boolean;
  /** Over the list, once it is known what is in it. */
  heading: ReactNode;
  /** Beside Otto when nobody is hired. */
  empty: ReactNode;
  companyName: string | null;
  chatOffReason: string | null;
  /** On a phone, inside a company: rows in place of cards. */
  isRows: boolean;
  schedulesForExpert: (expert: Expert) => GraphExecutionJobInfo[];
  renderExpert: (expert: Expert) => ReactNode;
  onAutopilotChat: () => void;
}

export function TeamRoster({
  isLoading,
  isError,
  experts,
  visibleExperts,
  isNarrowed,
  isTeamShown,
  heading,
  empty,
  companyName,
  chatOffReason,
  isRows,
  schedulesForExpert,
  renderExpert,
  onAutopilotChat,
}: Props) {
  // Otto reports on the whole team, so its summary ignores the toolbar.
  const summary = getAutopilotSummary({ experts, schedulesForExpert });
  const otto = isRows ? (
    <OttoRow chatOffReason={chatOffReason} onChat={onAutopilotChat} />
  ) : (
    <AutopilotCard
      skillCount={summary.skillCount}
      scheduleCount={summary.scheduleCount}
      workflowCount={summary.workflowCount}
      companyName={companyName}
      chatOffReason={chatOffReason}
      onChat={onAutopilotChat}
    />
  );
  const Placeholder = isRows ? ExpertRowSkeleton : ExpertTeamCardSkeleton;

  if (!isLoading && isNarrowed && visibleExperts.length === 0) {
    return isError ? null : (
      <Text variant="body" tone="muted" className="mx-4">
        {isTeamShown ? "None of your own experts" : "No experts"} match that
        search or filter.
      </Text>
    );
  }

  return (
    <section aria-label="Experts" className="flex flex-col gap-4">
      {isLoading ? null : heading}
      <ExpertList isRows={isRows}>
        {/* Otto is pinned rather than filtered — it is always on the
            team, so it stays put unless the roster is being narrowed. */}
        {isNarrowed && !isLoading ? null : otto}
        {isLoading
          ? [0, 1, 2].map((index) => <Placeholder key={index} />)
          : visibleExperts.map(renderExpert)}
        {isRows ? null : empty}
      </ExpertList>
      {isRows ? empty : null}
    </section>
  );
}
