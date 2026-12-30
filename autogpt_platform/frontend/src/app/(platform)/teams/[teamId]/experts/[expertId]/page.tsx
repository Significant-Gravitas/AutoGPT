"use client";

import { notFound, useParams } from "next/navigation";

import { useTeamPagesGate } from "../../../useTeamPagesGate";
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
