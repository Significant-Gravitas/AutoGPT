"use client";

import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { Text } from "@/components/atoms/Text/Text";
import { nameInTitle } from "../CustomerSetups/names";
import { OrganizationHead } from "../OrganizationHead";
import { StaffDialog } from "../StaffDialog";
import { useOrganizationSwitch } from "./useOrganizationSwitch";

interface Props {
  org: OrgPlanSummary;
  onClose: () => void;
}

export function TurnOffDialog({ org, onClose }: Props) {
  const toggle = useOrganizationSwitch(org);

  return (
    <StaffDialog
      title={`Turn organizations off for ${nameInTitle(org.name)}?`}
      maxWidth="30rem"
      error={toggle.error}
      keepLabel="Cancel"
      actionLabel="Turn off"
      isSending={toggle.isSending}
      onAction={() => toggle.turn(false, onClose)}
      onClose={onClose}
    >
      {nameInTitle(org.name) === org.name ? null : (
        <OrganizationHead org={org} />
      )}
      <Text variant="body" tone="secondary">
        Its members and invitees lose organization settings and the switcher
        within a minute, unless they have access of their own. It stays off
        whoever owns it, until you turn it back on. Memberships, data and the
        plan are kept.
      </Text>
    </StaffDialog>
  );
}
