"use client";

import { Mail01Icon } from "@hugeicons/core-free-icons";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { firstName, memberRowId, personName } from "../../helpers";
import { leaveMail, mailtoHref } from "../../mail";
import { Outcomes } from "../Outcomes";
import { ReturnFocusTo } from "../ReturnFocusTo";
import { leavingOutcomes, whoCanRemove } from "./helpers";

interface Props {
  org: OrgResponse;
  leaver: OrgMemberResponse;
  owner: OrgMemberResponse;
  members: OrgMemberResponse[];
  isOpen: boolean;
  onClose: () => void;
}

// Nobody can leave an organization by themselves today: this says who can
// remove them, and writes to the owner.
export function LeaveDialog({
  org,
  leaver,
  owner,
  members,
  isOpen,
  onClose,
}: Props) {
  const ownerName = firstName(owner);
  const mail = leaveMail({
    orgName: org.name,
    ownerEmail: owner.email,
    ownerName,
    senderName: personName(leaver),
  });

  return (
    <Dialog
      title={`Leaving ${org.name}`}
      styling={{ maxWidth: "35rem" }}
      controlled={{
        isOpen,
        set: (open) => {
          if (!open) onClose();
        },
      }}
    >
      <Dialog.Content>
        <ReturnFocusTo elementId={memberRowId(leaver)} />
        <div className="flex flex-col gap-3">
          <Text variant="body" tone="secondary">
            You can&apos;t leave by yourself yet.{" "}
            {whoCanRemove(leaver, members, ownerName)} When that happens:
          </Text>
          <Outcomes outcomes={leavingOutcomes(leaver, org.name)} />
          <Text variant="small" tone="muted">
            The button opens an email to {ownerName}. Nothing is removed until{" "}
            {ownerName} does it.
          </Text>
        </div>
        <div className="flex flex-col gap-2 pt-6 lg:flex-row-reverse">
          <Button
            as="NextLink"
            href={mailtoHref(mail)}
            leadingIcon={Mail01Icon}
          >
            Ask {ownerName} to remove you
          </Button>
          <Button variant="secondary" onClick={onClose}>
            Stay at {org.name}
          </Button>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
