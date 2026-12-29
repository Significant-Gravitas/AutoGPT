"use client";

import { PencilEdit02Icon } from "@hugeicons/core-free-icons";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { Button } from "@/components/atoms/Button/Button";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Text } from "@/components/atoms/Text/Text";
import { CompanyAbout } from "@/components/contextual/CompanyAbout/CompanyAbout";
import { resolveOrgAvatarUrl } from "@/services/org-team/avatar";

import { EditOrgDialog } from "./components/EditOrgDialog/EditOrgDialog";
import { whoYouAre } from "./helpers";
import { useOrgHeader } from "./useOrgHeader";

interface Props {
  org: OrgResponse;
  members: OrgMemberResponse[];
  currentMember: OrgMemberResponse | null;
  isAdmin: boolean;
  onSaved: () => void;
}

export function OrgHeader({
  org,
  members,
  currentMember,
  isAdmin,
  onSaved,
}: Props) {
  const { isEditing, editKey, openEdit, closeEdit } = useOrgHeader({ isAdmin });

  return (
    <header className="flex flex-col gap-2" data-testid="org-header">
      {/* On a phone, "Edit" goes under a name that needs the whole width. */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex max-w-full min-w-0 items-center gap-3">
          <OrgTile
            name={org.name}
            avatarUrl={resolveOrgAvatarUrl(org.avatar_url ?? null)}
            size="xlarge"
          />
          <Text
            variant="h4"
            as="h1"
            leading="tight"
            className="min-w-0 [overflow-wrap:anywhere]"
          >
            {org.name}
          </Text>
        </div>
        {isAdmin ? (
          <Button
            variant="secondary"
            size="small"
            leadingIcon={PencilEdit02Icon}
            onClick={openEdit}
          >
            Edit
          </Button>
        ) : null}
      </div>
      {currentMember ? (
        <Text variant="body" tone="secondary">
          {whoYouAre({ orgName: org.name, members, currentMember })}
        </Text>
      ) : null}
      <CompanyAbout orgName={org.name} about={org.description} />
      {isAdmin && !org.description ? (
        <div>
          <Button
            variant="link-quiet"
            size="inline"
            tone="muted"
            onClick={openEdit}
          >
            Add a few lines about {org.name}
          </Button>
        </div>
      ) : null}
      {isAdmin ? (
        <EditOrgDialog
          key={editKey}
          org={org}
          isOpen={isEditing}
          onClose={closeEdit}
          onSaved={onSaved}
        />
      ) : null}
    </header>
  );
}
