"use client";

import { notFound } from "next/navigation";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";

import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";
import { AllTeamsView } from "./components/AllTeamsView/AllTeamsView";
import { useTeamPagesGate } from "./useTeamPagesGate";

export default function AllTeamsPage() {
  const gate = useTeamPagesGate();
  if (gate.status === "hidden") notFound();
  if (gate.status === "loading") return <AllTeamsSkeleton />;
  return (
    <>
      <OrganizationTabTitle page="All teams" />
      <AllTeamsView orgID={gate.orgID} orgName={gate.orgName} />
    </>
  );
}

function AllTeamsSkeleton() {
  return (
    <div className="mx-auto flex w-full max-w-[1180px] flex-col gap-4 px-4 py-6 sm:px-8">
      <OrganizationTabTitle page="All teams" />
      <Skeleton className="h-8 w-48" />
      <Skeleton className="h-64 w-full" />
    </div>
  );
}
