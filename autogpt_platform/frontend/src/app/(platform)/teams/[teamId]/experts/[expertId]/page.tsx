"use client";

import { notFound, useParams } from "next/navigation";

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
  const gate = useTeamPagesGate();
  if (gate.status === "hidden") notFound();
  if (gate.status === "loading") return <TeamExpertSkeleton />;
  if (gate.status === "failed") return <TeamPagesError />;
  if (gate.status !== "shown") {
    return <TeamElsewhere teamID={teamId} within={`/experts/${expertId}`} />;
  }
  return (
    <TeamExpertView
      key={`${gate.orgID}:${teamId}:${expertId}`}
      orgID={gate.orgID}
      teamID={teamId}
      expertID={expertId}
    />
  );
}
