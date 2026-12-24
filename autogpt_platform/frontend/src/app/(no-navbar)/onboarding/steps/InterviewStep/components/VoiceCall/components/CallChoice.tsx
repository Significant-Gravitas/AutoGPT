"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { isAndroidPhone } from "@/lib/platform";
import { Call02Icon, KeyboardIcon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";
import { PrivacyNote } from "../../../../BrainDumpStep/components/PrivacyNote";
import type { CallStartFailure } from "../helpers";
import { CallAura } from "./CallAura";
import { useCallChoice } from "./useCallChoice";

interface Props {
  // The microphone check, in place of the choice's buttons while it runs.
  check?: ReactNode;
  failure: CallStartFailure | null;
  onTalk: () => void;
  onTypeInstead: () => void;
}

export function CallChoice({
  check = null,
  failure,
  onTalk,
  onTypeInstead,
}: Props) {
  const { canCall, waitLabel, prefersTyping, waitMessage, error } =
    useCallChoice(failure);
  // On an Android phone typing leads and the call is the second choice.
  const isTypingFirst = canCall && isAndroidPhone();
  const typingLeads = prefersTyping || isTypingFirst;
  const talk = canCall && (
    <Button
      variant={typingLeads ? "secondary" : "primary"}
      size="large"
      leadingIcon={Call02Icon}
      disabled={waitLabel !== null}
      onClick={onTalk}
    >
      {waitLabel ?? "Talk to Otto"}
    </Button>
  );
  const type = (
    <Button
      variant={typingLeads ? "primary" : "secondary"}
      size="large"
      leadingIcon={KeyboardIcon}
      onClick={onTypeInstead}
    >
      {isTypingFirst ? "Type my answers" : "Type instead"}
    </Button>
  );
  return (
    <div className="flex w-full flex-col items-center gap-5">
      <CallAura levels={null} isActive={false} />
      {canCall && !check && (
        <Text variant="body" tone="muted" align="center" className="max-w-md">
          {isTypingFirst
            ? "Type your answers, or talk it through with Otto on a short call."
            : "Talk it through with Otto on a short call, or type if you'd rather."}
        </Text>
      )}
      {check ?? (
        <div className="flex flex-wrap items-center justify-center gap-3">
          {isTypingFirst ? (
            <>
              {type}
              {talk}
            </>
          ) : (
            <>
              {talk}
              {type}
            </>
          )}
        </div>
      )}
      {waitMessage && (
        <Text
          variant="small"
          tone="secondary"
          role="status"
          align="center"
          className="max-w-md"
        >
          {waitMessage}
        </Text>
      )}
      {error && (
        <Text
          variant="small"
          tone="error"
          role="alert"
          align="center"
          className="max-w-md"
        >
          {error}
        </Text>
      )}
      <PrivacyNote />
    </div>
  );
}
