"use client";

import { useGetV2GetLibraryAgent } from "@/app/api/__generated__/endpoints/library/library";
import { okData } from "@/app/api/helpers";
import { useParams } from "next/navigation";
import { retryUnlessClientError } from "../NewAgentLibraryView/helpers";

// The route's only <title>: page.tsx gives Next none, so Next's streamed
// metadata can't overwrite this one after a full load (#17588).
export function AgentTabTitle() {
  const { id } = useParams<{ id: string }>();
  const { data: agent } = useGetV2GetLibraryAgent(id, {
    query: { select: okData, retry: retryUnlessClientError },
  });

  return (
    <title>
      {agent
        ? `${agent.name} - Library - AutoGPT Platform`
        : "Library – AutoGPT Platform"}
    </title>
  );
}
