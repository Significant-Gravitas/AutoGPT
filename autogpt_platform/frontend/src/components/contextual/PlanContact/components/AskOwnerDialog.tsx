import { useRef, useState } from "react";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { hasNoPlan, hasPlanEnded } from "@/services/org-team/plan-status";

import { askTitle, recipientLabels, writeToOwner } from "../owner-message";
import { ChoicePills } from "./ChoicePills";
import { MessageActions } from "./MessageActions";
import { MessagePreview } from "./MessagePreview";
import { OtherRecipients } from "./OtherRecipients";

// More pills than these would push the message off a phone.
const PILLS = 5;

interface Props {
  isOpen: boolean;
  plan: OrgPlanResponse;
  orgName: string;
  recipients: OrgMemberResponse[];
  sender: OrgMemberResponse | null;
  onClose: () => void;
}

export function AskOwnerDialog({
  isOpen,
  plan,
  orgName,
  recipients,
  sender,
  onClose,
}: Props) {
  const [recipientID, setRecipientID] = useState(recipients[0].user_id);
  const recipient =
    recipients.find((member) => member.user_id === recipientID) ??
    recipients[0];
  const message = writeToOwner({ plan, orgName, recipient, sender });

  // One chosen among the others gets a pill, which stays for the way back. So
  // does one who was among the first when they were chosen and no longer is.
  const [addedID, setAddedID] = useState<string | null>(null);
  const first = recipients.slice(0, PILLS);
  const extraID = first.includes(recipient) ? addedID : recipient.user_id;
  const shown = [
    ...first,
    ...recipients.slice(PILLS).filter((member) => member.user_id === extraID),
  ];
  const { onPill, inMenu } = recipientLabels(recipients);
  const others = recipients.filter((member) => !shown.includes(member));

  const pills = useRef<HTMLDivElement>(null);
  const hasJustChosen = useRef(false);

  function chooseAnother(userID: string) {
    hasJustChosen.current = true;
    setAddedID(userID);
    setRecipientID(userID);
  }

  // The focus goes to the pill just added: the menu no longer lists that person,
  // and its button is gone once nobody else is left.
  function focusNewPill(event: Event) {
    if (!hasJustChosen.current) return;
    hasJustChosen.current = false;
    event.preventDefault();
    pills.current?.querySelector<HTMLInputElement>("input:checked")?.focus();
  }

  return (
    <Dialog
      title={askTitle(plan, orgName, recipient)}
      styling={{ maxWidth: "34rem" }}
      controlled={{
        isOpen,
        set: (open) => {
          if (!open) onClose();
        },
      }}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-4">
          {recipients.length > 1 ? (
            <div ref={pills}>
              <ChoicePills
                label="Send it to"
                name="ask-recipient"
                options={shown.map((member) => ({
                  value: member.user_id,
                  label: onPill(member),
                }))}
                value={recipient.user_id}
                onChange={setRecipientID}
              >
                {others.length > 0 ? (
                  <OtherRecipients
                    people={others.map((member) => ({
                      id: member.user_id,
                      label: inMenu(member),
                    }))}
                    onChoose={chooseAnother}
                    onCloseAutoFocus={focusNewPill}
                  />
                ) : null}
              </ChoicePills>
            </div>
          ) : null}
          <MessagePreview message={message} />
          {hasNoPlan(plan) || hasPlanEnded(plan) ? null : (
            <Text variant="small" tone="secondary">
              Add your question before you send it.
            </Text>
          )}
        </div>
        <MessageActions message={message} />
      </Dialog.Content>
    </Dialog>
  );
}
