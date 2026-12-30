"use client";

import { Mail01Icon } from "@hugeicons/core-free-icons";

import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { firstName, memberRowId, personName } from "../../helpers";
import { leaveMail, mailtoHref } from "../../mail";
import { Outcomes } from "../Outcomes";
import { ReturnFocusTo } from "../ReturnFocusTo";
import { leavingOutcomes, stayWords, whoCanRemove } from "./helpers";

interface Props {
  org: OrgResponse;
  leaver: OrgMemberResponse;
  owner: OrgMemberResponse;
  members: OrgMemberResponse[];
  // Undefined where the leaver can't read them.
  invitations: InvitationResponse[] | undefined;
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
  invitations,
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
      // On a computer the button to close lies over the end of the title.
      title={<span className="block lg:pr-10">Leaving {org.name}</span>}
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
          <Outcomes
            // An invitation doesn't say who sent it, and somebody who sent
            // one as an admin may be none by now.
            outcomes={leavingOutcomes(org.name, invitations?.length !== 0)}
          />
          <Text variant="small" tone="muted">
            The button opens an email to {ownerName}. Nothing is removed until{" "}
            {ownerName} does it.
          </Text>
        </div>
        {/* On a phone the list is longer than the screen. */}
        <div className="sticky bottom-0 flex flex-col gap-2 bg-surface pt-4 lg:static lg:flex-row-reverse lg:pt-6">
          <Button
            as="NextLink"
            href={mailtoHref(mail)}
            leadingIcon={Mail01Icon}
          >
            Ask {ownerName} to remove you
          </Button>
          <Button variant="secondary" onClick={onClose}>
            {stayWords(org.name).button}
          </Button>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
