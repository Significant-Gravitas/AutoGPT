"use client";

import Link from "next/link";
import { Alert02Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { AttentionCard } from "@/components/organisms/AttentionCard/AttentionCard";
import type { SaveableSecret } from "@/lib/secret-detection";
import { cn } from "@/lib/utils";

interface Props {
  visible: boolean;
  /** Who the message goes to: Otto, or the expert the chat is with. */
  assistantName: string;
  /** A key in the draft whose service we know, offered to save instead. */
  saveable?: SaveableSecret | null;
  onSave?: () => void;
  className?: string;
}

/** Shown while the draft holds something shaped like a key. Sending stays
 *  possible, and the text changes only when the person saves the key as a
 *  connection. The status region stays mounted, hidden and empty, so screen
 *  readers announce the warning when it appears inside it; a region mounted
 *  with its text is often not announced. */
export function SecretPasteNotice({
  visible,
  assistantName,
  saveable,
  onSave,
  className,
}: Props) {
  const offer = visible && onSave ? saveable : null;
  return (
    <div
      role="status"
      data-testid="secret-paste-notice"
      className={visible ? cn("w-full", className) : "sr-only"}
    >
      {visible && (
        <AttentionCard.Root variant="warning" density="compact">
          <AttentionCard.Row align={offer ? "start" : "center"}>
            <AttentionCard.Icon nudge={!!offer}>
              <Icon icon={Alert02Icon} className="h-4 w-4" aria-hidden />
            </AttentionCard.Icon>
            {offer ? (
              // The button sits beside the text, and under it on a phone.
              <AttentionCard.Content>
                <div className="flex flex-col gap-2 md:flex-row md:items-center md:gap-3">
                  <Text
                    variant="body"
                    leading="5"
                    tone="inherit"
                    as="span"
                    className="min-w-0 flex-1"
                  >
                    This looks like {article(offer.service)} {offer.service}{" "}
                    {offer.noun}. Anything you send here is saved in the chat.
                    To let {assistantName} use it, save it as a connection
                    instead.
                  </Text>
                  <AttentionCard.Actions placement="inline">
                    <Button
                      type="button"
                      variant="secondary"
                      size="small"
                      onClick={onSave}
                    >
                      Save as a connection
                    </Button>
                  </AttentionCard.Actions>
                </div>
              </AttentionCard.Content>
            ) : (
              <AttentionCard.Content asChild>
                <Text variant="body" leading="5" tone="inherit" as="span">
                  This looks like an API key or other secret. Anything you send
                  here is saved in the chat. To let {assistantName} use a key,
                  add it under{" "}
                  <Link
                    href="/settings/integrations"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="font-medium underline underline-offset-2"
                  >
                    Integrations
                  </Link>{" "}
                  instead.
                </Text>
              </AttentionCard.Content>
            )}
          </AttentionCard.Row>
        </AttentionCard.Root>
      )}
    </div>
  );
}

function article(word: string) {
  return /^[AEIOU]/i.test(word) ? "an" : "a";
}
