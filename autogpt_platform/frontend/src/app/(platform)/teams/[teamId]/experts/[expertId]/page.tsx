"use client";

import { notFound, useParams, useSearchParams } from "next/navigation";

import { OrganizationsOff } from "@/app/(platform)/components/OrganizationsOff/OrganizationsOff";
import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";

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
  // What was opened in the team, for whoever has to switch to its organization.
  const page = `/experts/${expertId}`;
  const within = search ? `${page}?${search}` : page;
  const gate = useTeamPagesGate();
  if (gate.status === "hidden") notFound();
  if (gate.status === "off") {
    return (
      <>
        <OrganizationTabTitle page="Experts" otherwise="Teams" />
        <OrganizationsOff page="teams" />
      </>
    );
  }
  if (gate.status === "loading") {
    return (
      <>
        <OrganizationTabTitle page="Experts" />
        <TeamExpertSkeleton />
      </>
    );
  }
  if (gate.status === "failed") return <TeamPagesError />;
  if (gate.status !== "shown") {
    return <TeamElsewhere teamID={teamId} within={within} />;
  }
  return (
    <>
      <OrganizationTabTitle page="Experts" />
      <TeamExpertView
        key={`${gate.orgID}:${teamId}:${expertId}`}
        orgID={gate.orgID}
        orgName={gate.orgName}
        teamID={teamId}
        expertID={expertId}
        within={within}
      />
    </>
  );
}
