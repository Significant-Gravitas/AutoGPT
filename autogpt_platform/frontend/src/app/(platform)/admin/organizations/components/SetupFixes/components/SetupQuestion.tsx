"use client";

import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";
import { AccountCard, getServerFacts } from "../../AddressCheck/AccountCard";
import { AccountQuestion } from "../../AddressCheck/AccountQuestion";
import {
  describeDestination,
  type Destination,
  toDestinationTerms,
} from "../destination";
import { describeNewOne } from "../newOne";
import { DestinationPicker } from "./DestinationPicker";

interface Props {
  email: string;
  choice: SetupChoice;
  isSending: boolean;
  onAnswer: (patch: Partial<ChangedCustomerSetup>) => void;
}

/** What the server asks back instead of saving: whose account it is, or which
 * organization is meant. */
export function SetupQuestion({ email, choice, isSending, onAnswer }: Props) {
  const { account } = choice;
  const [destination, setDestination] = useState<Destination | null>(null);

  if (account) {
    return (
      <div className="flex flex-col gap-3">
        <AccountCard
          email={account.email_now ?? email}
          facts={getServerFacts(account)}
        />
        {account.email_now ? (
          <Text variant="body" tone="secondary" className="break-words">
            {`They signed in with ${email} before, and changed their address since.`}
          </Text>
        ) : null}
        <AccountQuestion
          disabled={isSending}
          onConfirm={() => onAnswer({ confirmed_account_id: account.id })}
        />
      </div>
    );
  }

  const organizations = choice.without_plan ?? [];
  const isNamed = destination?.kind !== "new" || !!destination.name.trim();

  function handleChange(next: Destination) {
    const isNewlyNew =
      next.kind === "new" && destination?.kind !== "new" && choice.named;
    setDestination(
      isNewlyNew ? { kind: "new", name: choice.named ?? "" } : next,
    );
  }

  return (
    <div className="flex flex-col items-start gap-3">
      <div className="flex w-full flex-col gap-2">
        <Text variant="body" weight="medium">
          Which organization?
        </Text>
        <DestinationPicker
          organizations={organizations}
          value={destination}
          onChange={handleChange}
          newNote={describeNewOne()}
          disabled={isSending}
        />
      </div>
      <Button
        type="button"
        variant="secondary"
        size="small"
        disabled={isSending || !destination || !isNamed}
        onClick={() => {
          if (destination) onAnswer(toDestinationTerms(destination));
        }}
      >
        {destination && isNamed ? describeDestination(destination) : "Choose"}
      </Button>
    </div>
  );
}
