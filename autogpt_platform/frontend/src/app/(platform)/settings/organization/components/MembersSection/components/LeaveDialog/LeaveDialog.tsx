"use client";

import { Mail01Icon } from "@hugeicons/core-free-icons";

import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { Button } from "@/components/atoms/Button/Button";
import { nameOnRecord } from "@/components/contextual/PlanContact/message";
import { askedAs } from "@/components/contextual/PlanContact/owner-message";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { memberRowId, personName, wordsFor } from "../../helpers";
import { leaveMail, mailtoHref } from "../../mail";
import { DialogFoot } from "../DialogFoot";
import { Outcomes } from "../Outcomes";
import { ReturnFocusTo } from "../ReturnFocusTo";
import { leavingOutcomes, stayWords, whoCanRemove } from "./helpers";

interface Props {
  org: OrgResponse;
  leaver: OrgMemberResponse;
  owner: OrgMemberResponse;
  members: OrgMemberResponse[];
  // Those nobody has accepted yet. Null for somebody who may not read them.
  waiting: InvitationResponse[] | null;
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
  waiting,
  isOpen,
  onClose,
}: Props) {
  const ownerName = askedAs(owner);
  const mail = leaveMail({
    orgName: org.name,
    ownerEmail: owner.email,
    ownerName: nameOnRecord(owner.name),
    senderName: personName(leaver),
  });

  return (
    <Dialog
      // On a computer the button to close lies over the end of the title.
      title={
        <span className="block leading-snug lg:pr-10">Leaving {org.name}</span>
      }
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
          <Outcomes outcomes={leavingOutcomes(leaver, org.name, waiting)} />
        </div>
        <DialogFoot>
          <Text variant="small" tone="muted">
            The button opens an email to {ownerName}. Nothing is removed until{" "}
            {ownerName} does it.
          </Text>
          <div className="flex flex-col gap-2 lg:flex-row-reverse">
            <Button
              as="NextLink"
              href={mailtoHref(mail)}
              leadingIcon={Mail01Icon}
            >
              Ask {wordsFor(owner, ownerName).them} to remove you
            </Button>
            <Button variant="secondary" onClick={onClose}>
              {stayWords(org.name).button}
            </Button>
          </div>
        </DialogFoot>
      </Dialog.Content>
    </Dialog>
  );
}
