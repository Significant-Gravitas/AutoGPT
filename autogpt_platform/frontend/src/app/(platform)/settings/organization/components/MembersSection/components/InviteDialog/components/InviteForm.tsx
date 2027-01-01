import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { ASK_FOR_SEATS_URL } from "../../../plan";
import { InlineLink } from "../../InlineLink";
import { SEND_BUTTON_ID, sendLabel } from "../helpers";
import type { useInviteDialog } from "../useInviteDialog";
import { AddressField } from "./AddressField";
import { RoleField } from "./RoleField";
import { TeamsField } from "./TeamsField";

interface Props {
  invite: ReturnType<typeof useInviteDialog>;
  teams: TeamResponse[];
  isOwner: boolean;
  ownerName: string | null;
}

export function InviteForm({ invite, teams, isOwner, ownerName }: Props) {
  const { line, sending, toSend } = invite;
  const isSending = sending !== null;
  const { missingSeats } = line;

  return (
    <div className="flex flex-col gap-5">
      <AddressField
        addresses={invite.addresses}
        draft={invite.draft}
        onDraftChange={invite.setDraft}
        onAdd={invite.addEmails}
        onRemove={invite.removeEmail}
        isSending={isSending}
      />
      <RoleField
        role={invite.role}
        onChange={invite.setRole}
        isOwner={isOwner}
        ownerName={ownerName}
        disabled={isSending}
      />
      {teams.length > 0 ? (
        <TeamsField
          teams={teams}
          chosenIds={invite.teamIds}
          onToggle={invite.toggleTeam}
          onChoose={() => invite.setIsChoosingTeams(true)}
          disabled={isSending}
        />
      ) : null}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between lg:gap-6">
        <Text variant="small" as="div" tone="secondary" aria-live="polite">
          {line.text}{" "}
          {missingSeats > 0 && !isSending ? (
            <InlineLink href={`${ASK_FOR_SEATS_URL}&count=${missingSeats}`}>
              Ask for {missingSeats} more{" "}
              {missingSeats === 1 ? "seat" : "seats"}
            </InlineLink>
          ) : null}
        </Text>
        <Button
          id={SEND_BUTTON_ID}
          className="w-full shrink-0 lg:w-auto"
          loading={isSending}
          disabled={!toSend.some((address) => address.isSent)}
          // Safari gives a pressed button no focus: the field would put its
          // address into the list, and move this button from under the pointer.
          onMouseDown={(event) => event.preventDefault()}
          onClick={invite.handleSend}
        >
          {sending
            ? `Sending ${sending.at} of ${sending.of}`
            : sendLabel(toSend)}
        </Button>
      </div>
    </div>
  );
}
