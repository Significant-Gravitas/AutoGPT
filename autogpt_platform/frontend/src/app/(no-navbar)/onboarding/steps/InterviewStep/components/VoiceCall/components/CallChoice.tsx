"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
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
  return (
    <div className="flex w-full flex-col items-center gap-5">
      <CallAura levels={null} isActive={false} />
      {canCall && !check && (
        <Text variant="body" tone="muted" align="center" className="max-w-md">
          Talk it through with Otto on a short call, or type if you&apos;d
          rather.
        </Text>
      )}
      {check ?? (
        <div className="flex flex-wrap items-center justify-center gap-3">
          {canCall && (
            <Button
              variant={prefersTyping ? "secondary" : "primary"}
              size="large"
              leadingIcon={Call02Icon}
              disabled={waitLabel !== null}
              onClick={onTalk}
            >
              {waitLabel ?? "Talk to Otto"}
            </Button>
          )}
          <Button
            variant={prefersTyping ? "primary" : "secondary"}
            size="large"
            leadingIcon={KeyboardIcon}
            onClick={onTypeInstead}
          >
            Type instead
          </Button>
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
