"use client";

import { notFound, useSearchParams } from "next/navigation";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import { useOrgTeamStore } from "@/services/org-team/store";
import { MembersSkeleton } from "./components/MembersSection/components/MembersSkeleton";
import { MyInvitationsSection } from "./components/MyInvitationsSection/MyInvitationsSection";
import { PersonalOrgSettings } from "./components/PersonalOrgSettings/PersonalOrgSettings";
import { TeamOrgSettings } from "./components/TeamOrgSettings/TeamOrgSettings";
import { resolveTab } from "./components/TeamOrgSettings/helpers";
import { useOrganizationSettingsPage } from "./useOrganizationSettingsPage";

export default function OrganizationSettingsPage() {
  const { enabled, ready } = useFlagStatus(Flag.SHOW_ORG_SETTINGS);
  if (!ready) return <OrganizationSettingsSkeleton />;
  if (!enabled) notFound();
  return <OrganizationSettingsPageContent />;
}

function OrganizationSettingsSkeleton() {
  const tab = resolveTab(useSearchParams().get("tab"), true);
  const { activeOrgID, orgs } = useOrgTeamStore();
  const org = orgs.find((org) => org.id === activeOrgID);
  if (org && !org.isPersonal && tab === "members")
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
  if (!org.is_personal)
    return (
      <div className="py-6">
        <TeamOrgSettings
          org={org}
          members={members}
          currentMember={currentMember}
          isOwner={isOwner}
          isAdmin={isAdmin}
          onOrgChanged={refetchOrg}
          onMembersChanged={refetchMembers}
        />
      </div>
    );
  return (
    <div className="flex flex-col gap-8 py-6">
      <div>
        <Text variant="h3" as="h1">
          Organization
        </Text>
        <Text variant="body" tone="muted">
          Manage {org.name}, your personal organization
        </Text>
      </div>
      <MyInvitationsSection />
      <PersonalOrgSettings
        org={org}
        isAdmin={isAdmin}
        onOrgChanged={refetchOrg}
      />
    </div>
  );
}
