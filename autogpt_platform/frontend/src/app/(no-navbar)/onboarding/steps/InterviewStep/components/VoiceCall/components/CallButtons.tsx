"use client";

import { Button } from "@/components/atoms/Button/Button";
import { CallEnd01Icon, KeyboardIcon } from "@hugeicons/core-free-icons";
import type { VoiceCallState } from "../useVoiceCall";

interface Props {
  call: VoiceCallState;
}

// The ways out of a call while it runs.
export function CallButtons({ call }: Props) {
  return (
    <div className="flex flex-wrap items-center justify-center gap-3">
      <Button
        variant="destructive"
        size="large"
        leadingIcon={CallEnd01Icon}
        disabled={
          (call.phase !== "live" && call.phase !== "reconnecting") ||
          call.isHangingUp
        }
        onClick={call.hangUp}
      >
        Hang up
      </Button>
      {/* Not while a dropped call re-attaches: its words are still on their
          way, and the relay holds the call for the re-attach. */}
      {call.phase !== "reconnecting" && (
        <Button
          variant="ghost"
          size="large"
          leadingIcon={KeyboardIcon}
          onClick={() => void call.typeInstead()}
        >
          Type instead
        </Button>
      )}
    </div>
  );
}
