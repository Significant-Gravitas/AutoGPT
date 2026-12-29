"use client";

import { notFound } from "next/navigation";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";

import { AllTeamsView } from "./components/AllTeamsView/AllTeamsView";
import { useTeamPagesGate } from "./useTeamPagesGate";

export default function AllTeamsPage() {
  const gate = useTeamPagesGate();
  if (gate.status === "hidden") notFound();
  if (gate.status === "loading") return <AllTeamsSkeleton />;
  return <AllTeamsView orgID={gate.orgID} orgName={gate.orgName} />;
}

function AllTeamsSkeleton() {
  return (
    <div className="mx-auto flex w-full max-w-[1180px] flex-col gap-5 px-4 py-6 sm:px-8 md:px-12">
      <Skeleton className="h-28 w-full" />
      <Skeleton className="h-64 w-full" />
    </div>
  );
}
