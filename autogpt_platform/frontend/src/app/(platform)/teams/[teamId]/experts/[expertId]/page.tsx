"use client";

import { notFound, useParams, useSearchParams } from "next/navigation";

import { TeamPagesError } from "../../../components/TeamPagesError";
import { useTeamPagesGate } from "../../../useTeamPagesGate";
import { TeamElsewhere } from "../../components/TeamElsewhere/TeamElsewhere";
import {
  TeamExpertSkeleton,
  TeamExpertView,
} from "./components/TeamExpertView/TeamExpertView";

export default function TeamExpertPage() {
  const { teamId, expertId } = useParams<{
    teamId: string;
    expertId: string;
  }>();
  const search = useSearchParams().toString();
  const gate = useTeamPagesGate();
  if (gate.status === "hidden") notFound();
  if (gate.status === "loading") return <TeamExpertSkeleton />;
  if (gate.status === "failed") return <TeamPagesError />;
  if (gate.status !== "shown") {
    const page = `/experts/${expertId}`;
    return (
      <TeamElsewhere
        teamID={teamId}
        within={search ? `${page}?${search}` : page}
      />
    );
  }
  return (
    <TeamExpertView
      key={`${gate.orgID}:${teamId}:${expertId}`}
      orgID={gate.orgID}
      orgName={gate.orgName}
      teamID={teamId}
      expertID={expertId}
    />
  );
}
