"use client";

import { useId, type ClipboardEvent, type KeyboardEvent } from "react";

import { Text } from "@/components/atoms/Text/Text";
import { isKey } from "@/lib/keyboard";
import { cn } from "@/lib/utils";

import {
  hasSeparator,
  SEND_BUTTON_ID,
  splitAddresses,
  type Address,
} from "../helpers";
import { AddressRow } from "./AddressRow";

interface Props {
  addresses: Address[];
  draft: string;
  onDraftChange: (draft: string) => void;
  onAdd: (emails: string[]) => void;
  onRemove: (email: string) => void;
  isSending: boolean;
}

// A comma, a space, a new line or a paste ends an address, and it moves out of
// the field into the list with its answer.
export function AddressField({
  addresses,
  draft,
  onDraftChange,
  onAdd,
  onRemove,
  isSending,
}: Props) {
  const id = useId();
  const isEmpty = addresses.length === 0;

  function addDraft() {
    const typed = splitAddresses(draft);
    if (typed.length > 0) onAdd(typed);
    onDraftChange("");
  }

  function handleChange(text: string) {
    if (!hasSeparator(text)) {
      onDraftChange(text);
      return;
    }
    const isLastOpen = !hasSeparator(text.slice(-1));
    const typed = splitAddresses(text);
    onDraftChange(isLastOpen ? (typed.pop() ?? "") : "");
    if (typed.length > 0) onAdd(typed);
  }

  function handleKeyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (!isKey(event, "Enter")) return;
    event.preventDefault();
    addDraft();
  }

  function handlePaste(event: ClipboardEvent<HTMLInputElement>) {
    if (draft !== "") return;
    const pasted = splitAddresses(event.clipboardData.getData("text"));
    if (pasted.length === 0) return;
    event.preventDefault();
    onAdd(pasted);
  }

  return (
    <div className="flex flex-col gap-2">
      <Text as="label" htmlFor={id} variant="body" weight="medium">
        Email addresses
      </Text>
      <div className="rounded-xl border border-border-base focus-within:border-border-strong">
        {isEmpty ? null : (
          <ul
            aria-label="Email addresses"
            className="flex max-h-60 flex-col divide-y divide-separator overflow-y-auto"
          >
            {addresses.map((address) => (
              <AddressRow
                key={address.email}
                address={address}
                onRemove={isSending ? undefined : () => onRemove(address.email)}
              />
            ))}
          </ul>
        )}
        {isSending ? null : (
          <input
            id={id}
            type="text"
            inputMode="email"
            autoComplete="off"
            autoCapitalize="none"
            spellCheck={false}
            value={draft}
            placeholder={
              isEmpty ? "Type or paste email addresses" : "Add another"
            }
            onChange={(event) => handleChange(event.target.value)}
            onKeyDown={handleKeyDown}
            onPaste={handlePaste}
            onBlur={(event) => {
              if (event.relatedTarget?.id !== SEND_BUTTON_ID) addDraft();
            }}
            className={cn(
              "w-full bg-transparent px-3 text-body-lg placeholder:text-placeholder focus:outline-none md:text-body",
              isEmpty ? "pt-2.5 pb-10" : "border-t border-separator py-2.5",
            )}
          />
        )}
      </div>
    </div>
  );
}
