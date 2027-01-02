"use client";

import { notFound } from "next/navigation";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";

import { OrganizationsOff } from "@/app/(platform)/components/OrganizationsOff/OrganizationsOff";
import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";
import { AllTeamsView } from "./components/AllTeamsView/AllTeamsView";
import { OwnPlaceTeams } from "./components/OwnPlaceTeams/OwnPlaceTeams";
import { TeamPagesError } from "./components/TeamPagesError";
import { useTeamPagesGate } from "./useTeamPagesGate";

export default function AllTeamsPage() {
  const gate = useTeamPagesGate();
  switch (gate.status) {
    case "hidden":
      return notFound();
    case "off":
      return (
        <>
          <OrganizationTabTitle page="All teams" otherwise="Teams" />
          <OrganizationsOff page="teams" />
        </>
      );
    case "loading":
      return <AllTeamsSkeleton />;
    case "failed":
      return <TeamPagesError />;
    case "own":
      return <OwnPlaceTeams />;
    case "shown":
      return (
        <>
          <OrganizationTabTitle page="All teams" />
          <AllTeamsView orgID={gate.orgID} orgName={gate.orgName} />
        </>
      );
    default:
      return gate satisfies never;
  }
}

function AllTeamsSkeleton() {
  return (
    <div className="mx-auto flex w-full max-w-[1180px] flex-col gap-5 px-4 py-6 sm:px-8 md:px-12">
      <OrganizationTabTitle page="All teams" />
      <Skeleton className="h-28 w-full" />
      <Skeleton className="h-64 w-full" />
    </div>
  );
}
