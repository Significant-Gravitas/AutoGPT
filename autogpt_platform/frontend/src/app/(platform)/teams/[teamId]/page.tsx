"use client";

import { notFound, useParams } from "next/navigation";

import { TeamPagesError } from "../components/TeamPagesError";
import { useTeamPagesGate } from "../useTeamPagesGate";
import { TeamElsewhere } from "./components/TeamElsewhere/TeamElsewhere";
import { TeamPlaceSkeleton } from "./components/TeamPlaceSkeleton";
import {
  MAIN_CLASS,
  TeamPlaceView,
} from "./components/TeamPlaceView/TeamPlaceView";

export default function TeamPlacePage() {
  const { teamId } = useParams<{ teamId: string }>();
  const gate = useTeamPagesGate();
  if (gate.status === "hidden") notFound();
  if (gate.status === "loading") {
    return (
      <main className={MAIN_CLASS}>
        <TeamPlaceSkeleton />
      </main>
    );
  }
  if (gate.status === "failed") return <TeamPagesError />;
  if (gate.status === "shown") {
    return (
      <TeamPlaceView
        key={`${gate.orgID}:${teamId}`}
        orgID={gate.orgID}
        orgName={gate.orgName}
        teamID={teamId}
      />
    );
  }
  return <TeamElsewhere teamID={teamId} />;
}
