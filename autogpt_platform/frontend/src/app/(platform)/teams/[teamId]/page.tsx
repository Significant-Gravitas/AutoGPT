"use client";

import { notFound, useParams } from "next/navigation";

import { useTeamPagesGate } from "../useTeamPagesGate";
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
  return (
    <TeamPlaceView
      key={`${gate.orgID}:${teamId}`}
      orgID={gate.orgID}
      orgName={gate.orgName}
      teamID={teamId}
    />
  );
}
