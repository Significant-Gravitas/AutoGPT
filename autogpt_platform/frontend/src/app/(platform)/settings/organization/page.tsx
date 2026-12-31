"use client";

import { notFound, useSearchParams } from "next/navigation";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import { useOrgTeamStore } from "@/services/org-team/store";
import { MembersSkeleton } from "./components/MembersSection/components/MembersSkeleton";
import { MyInvitationsSection } from "./components/MyInvitationsSection/MyInvitationsSection";
import { TeamOrgSettings } from "./components/TeamOrgSettings/TeamOrgSettings";
import { useLeaveInOwnPlace } from "./useLeaveInOwnPlace";
import { useOrganizationSettingsPage } from "./useOrganizationSettingsPage";

export default function OrganizationSettingsPage() {
  const { enabled, ready } = useFlagStatus(Flag.SHOW_ORG_SETTINGS);
  if (!ready) return <OrganizationSettingsSkeleton />;
  if (!enabled) notFound();
  return <OrganizationSettingsGate />;
}

function OrganizationSettingsGate() {
  const { place } = useLeaveInOwnPlace();
  const retryLookup = useOrgTeamStore((state) => state.retryLookup);
  if (place === "failed") {
    return (
      <div className="py-6">
        <ErrorCard
          responseError={{ message: "Couldn't load your organizations." }}
          context="organizations"
          onRetry={retryLookup}
        />
      </div>
    );
  }
  if (place !== "organization") return <OrganizationSettingsSkeleton />;
  return <OrganizationSettingsPageContent />;
}

function OrganizationSettingsSkeleton() {
  if (useSearchParams().get("tab") === "members")
    return (
      <div className="py-6">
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
    <div className="flex flex-col gap-8 py-6">
      <div>
        <Text variant="h3" as="h1">
          Organization
        </Text>
        <Text variant="body" tone="muted">
          Manage {org.name}
        </Text>
      </div>
      <MyInvitationsSection />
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
}
