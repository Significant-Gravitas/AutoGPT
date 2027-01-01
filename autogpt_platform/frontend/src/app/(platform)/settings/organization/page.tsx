"use client";

import { useSearchParams } from "next/navigation";
import { OrganizationsOff } from "@/app/(platform)/components/OrganizationsOff/OrganizationsOff";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useAskForOrganizations } from "@/services/org-team/useAskForOrganizations";
import { useOrganizationsAnswer } from "@/services/org-team/useOrganizationsAnswer";
import { MembersSkeleton } from "./components/MembersSection/components/MembersSkeleton";
import { TeamOrgSettings } from "./components/TeamOrgSettings/TeamOrgSettings";
import { resolveTab, SPEND_TAB } from "./components/TeamOrgSettings/helpers";
import { useLeaveInOwnPlace } from "./useLeaveInOwnPlace";
import { useOrganizationSettingsPage } from "./useOrganizationSettingsPage";

export default function OrganizationSettingsPage() {
  const organizations = useOrganizationsAnswer();
  switch (organizations) {
    case "loading":
      return <OrganizationSettingsSkeleton />;
    case "on":
      return <OrganizationSettingsGate />;
    case "off":
      return <OrganizationsOff page="settings" />;
    case "failed":
      return <OrganizationsError />;
    default:
      return organizations satisfies never;
  }
}

function OrganizationSettingsGate() {
  const { place } = useLeaveInOwnPlace();
  if (place === "failed") return <OrganizationsError />;
  if (place !== "organization") return <OrganizationSettingsSkeleton />;
  return <OrganizationSettingsPageContent />;
}

function OrganizationsError() {
  const askAgain = useAskForOrganizations();
  return (
    <div className="py-6">
      <ErrorCard
        responseError={{ message: "Couldn't load your organizations." }}
        context="organizations"
        onRetry={askAgain}
      />
    </div>
  );
}

function OrganizationSettingsSkeleton() {
  const address = useSearchParams().get("tab");
  // An old link to Spend goes on to its own page, past Members.
  const isMembers = address !== SPEND_TAB && resolveTab(address) === "members";
  const { activeOrgID, orgs } = useOrgTeamStore();
  const org = orgs.find((org) => org.id === activeOrgID);
  if (org && !org.isPersonal && isMembers)
    return (
      <div className="flex flex-col gap-8 py-6">
        <div className="flex flex-col gap-3">
          <Skeleton className="h-10 w-48" />
          <Skeleton className="h-4 w-40" />
        </div>
        <MembersSkeleton />
      </div>
    );
  return (
    <div className="flex flex-col gap-6 py-6">
      <Skeleton className="h-8 w-64" />
      <Skeleton className="h-40 w-full" />
    </div>
  );
}

function OrganizationSettingsPageContent() {
  const {
    org,
    members,
    currentMember,
    isOwner,
    isAdmin,
    isLoading,
    isError,
    errorMessage,
    refetchOrg,
    refetchMembers,
  } = useOrganizationSettingsPage();
  if (isLoading) return <OrganizationSettingsSkeleton />;
  if (isError || !org)
    return (
      <div className="py-6">
        <ErrorCard
          responseError={{ message: errorMessage }}
          reportMessage="Failed to load organization"
          context="organization settings"
          onRetry={() => {
            refetchOrg();
            refetchMembers();
          }}
        />
      </div>
    );
  return (
    <div className="py-6">
      <TeamOrgSettings
        org={org}
        members={members}
        currentMember={currentMember}
        isOwner={isOwner}
        isAdmin={isAdmin}
        onOrgChanged={refetchOrg}
      />
    </div>
  );
}
