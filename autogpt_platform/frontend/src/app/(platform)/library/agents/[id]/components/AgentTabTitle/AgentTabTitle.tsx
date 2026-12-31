"use client";

import { useGetV2GetLibraryAgent } from "@/app/api/__generated__/endpoints/library/library";
import { okData } from "@/app/api/helpers";
import { PLAIN_TITLE_ATTRIBUTE } from "@/services/analytics/page-title";
import { useParams } from "next/navigation";
import { retryUnlessClientError } from "../NewAgentLibraryView/helpers";

const LIBRARY_TITLE = "Library – AutoGPT Platform";
// Not the Library's: a screen reader hears of the way from there to here.
const PLAIN_TITLE = "Workflow – AutoGPT Platform";

// The route's only <title>: page.tsx gives Next none, so Next's streamed
// metadata can't overwrite this one after a full load (#17588).
export function AgentTabTitle() {
  const { id } = useParams<{ id: string }>();
  const { data: agent } = useGetV2GetLibraryAgent(id, {
    query: { select: okData, retry: retryUnlessClientError },
  });

  if (!agent) return <title>{LIBRARY_TITLE}</title>;
  const plainTitle = { [PLAIN_TITLE_ATTRIBUTE]: PLAIN_TITLE };
  return (
    <title {...plainTitle}>
      {`${agent.name} - Library - AutoGPT Platform`}
    </title>
  );
}
