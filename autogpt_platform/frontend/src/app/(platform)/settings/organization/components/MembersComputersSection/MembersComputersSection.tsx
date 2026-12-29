"use client";

import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { Text } from "@/components/atoms/Text/Text";
import { SettingRow } from "@/components/molecules/SettingRow/SettingRow";

import { useMembersComputersSection } from "./useMembersComputersSection";

interface Props {
  org: OrgResponse;
  isAdmin: boolean;
  onSaved: () => void;
}

export function MembersComputersSection({ org, isAdmin, onSaved }: Props) {
  const { isShown, computers, screens } = useMembersComputersSection({
    org,
    onSaved,
  });
  if (!isShown) return null;

  return (
    <section
      className="flex max-w-xl flex-col gap-4"
      data-testid="org-members-computers-section"
    >
      <Text variant="h4" as="h2">
        Members&apos; computers
      </Text>
      <SettingRow
        label="Members can use their own computers"
        description="Otto and their experts can work in a folder on a member's computer, in this organization's chats."
        checked={computers.isOn}
        readOnly={!isAdmin}
        onCheckedChange={computers.toggle}
      />
      <SettingRow
        label="Otto can see and control their screens"
        description="Only after the member says yes, and only where the computer allows it."
        checked={screens.isOn}
        disabled={!computers.isOn}
        readOnly={!isAdmin}
        onCheckedChange={screens.toggle}
      />
    </section>
  );
}
