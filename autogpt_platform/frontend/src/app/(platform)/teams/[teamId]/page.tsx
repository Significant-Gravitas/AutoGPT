"use client";

import { notFound, useParams } from "next/navigation";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";

import { useTeamPagesGate } from "../useTeamPagesGate";
import { TeamPlaceView } from "./components/TeamPlaceView/TeamPlaceView";

export default function TeamPlacePage() {
  const { teamId } = useParams<{ teamId: string }>();
  const gate = useTeamPagesGate();
  if (gate.status === "hidden") notFound();
  if (gate.status === "loading") return <TeamPlaceSkeleton />;
  return (
    <TeamPlaceView
      key={`${gate.orgID}:${teamId}`}
      orgID={gate.orgID}
      orgName={gate.orgName}
      teamID={teamId}
    />
  );
}

function TeamPlaceSkeleton() {
  return (
    <div className="mx-auto flex w-full max-w-[1180px] flex-col gap-4 px-4 py-6 sm:px-8">
      <Skeleton className="h-10 w-64" />
      <Skeleton className="h-8 w-80" />
      <Skeleton className="h-64 w-full" />
    </div>
  );
}
