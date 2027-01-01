"use client";

import { useGetV2GetLibraryAgent } from "@/app/api/__generated__/endpoints/library/library";
import { SpokenTitle } from "@/app/(platform)/components/SpokenTitle/SpokenTitle";
import { okData } from "@/app/api/helpers";
import { PLAIN_TITLE_ATTRIBUTE } from "@/services/analytics/page-title";
import { useParams } from "next/navigation";
import { retryUnlessClientError } from "../NewAgentLibraryView/helpers";

const LIBRARY_TITLE = "Library – AutoGPT Platform";
// Not the Library's: Next announces a page only when this changes.
const PLAIN_TITLE = "Workflow – AutoGPT Platform";

interface Props {
  /** Says the workflow's name to a screen reader too. Next's own announcer
   *  reads the plain title, the same for every workflow, so it says nothing
   *  on the way from one to another. */
  isAnnounced?: boolean;
}

// The route's only <title>: page.tsx gives Next none, so Next's streamed
// metadata can't overwrite this one after a full load (#17588).
export function AgentTabTitle({ isAnnounced = false }: Props) {
  const { id } = useParams<{ id: string }>();
  const { data: agent } = useGetV2GetLibraryAgent(id, {
    query: { select: okData, retry: retryUnlessClientError },
  });

  if (!agent) return <title>{LIBRARY_TITLE}</title>;
  const title = `${agent.name} - Library - AutoGPT Platform`;
  const plainTitle = { [PLAIN_TITLE_ATTRIBUTE]: PLAIN_TITLE };
  return (
    <>
      <title {...plainTitle}>{title}</title>
      {isAnnounced ? <SpokenTitle title={title} /> : null}
    </>
  );
}
