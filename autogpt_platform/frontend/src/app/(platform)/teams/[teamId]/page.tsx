"use client";

import { notFound, useParams, useSearchParams } from "next/navigation";

import { OrganizationsOff } from "@/app/(platform)/components/OrganizationsOff/OrganizationsOff";
import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";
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
  const search = useSearchParams().toString();
  const gate = useTeamPagesGate();
  switch (gate.status) {
    case "hidden":
      return notFound();
    case "off":
      return (
        <>
          <OrganizationTabTitle page="Team" otherwise="Teams" />
          <OrganizationsOff page="teams" />
        </>
      );
    case "loading":
      return (
        <main className={MAIN_CLASS}>
          <OrganizationTabTitle page="Team" />
          <TeamPlaceSkeleton />
        </main>
      );
    case "failed":
      return <TeamPagesError />;
    case "own":
      return (
        <TeamElsewhere
          teamID={teamId}
          within={search ? `?${search}` : undefined}
        />
      );
    case "shown":
      return (
        <TeamPlaceView
          key={`${gate.orgID}:${teamId}`}
          orgID={gate.orgID}
          orgName={gate.orgName}
          teamID={teamId}
        />
      );
    default:
      return gate satisfies never;
  }
}
