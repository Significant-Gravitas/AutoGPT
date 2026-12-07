"use client";

import {
  Copy02Icon,
  PencilEdit02Icon,
  StopIcon,
  Tick02Icon,
  VolumeHighIcon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { useState } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useCopilotUIStore } from "../../../../../store";
import { credentialMentionDisplayText } from "../../../../CredentialMention/helpers";
import { useTTSButton } from "../../useTTSButton";

interface Props {
  text: string;
  sessionID: string | null;
  /** A shared or archived thread has no composer to edit into. */
  readOnly: boolean;
}

interface ActionProps {
  label: string;
  icon: IconSvgElement;
  onClick: () => void;
}

function ToolbarAction({ label, icon, onClick }: ActionProps) {
  return (
    <Button
      type="button"
      variant="ghost"
      tone="quiet"
      size="icon-bar"
      shape="soft"
      leadingIcon={icon}
      aria-label={label}
      onClick={onClick}
    />
  );
}

/** What can be done with a message the user sent: copy it, put it back in
 *  the composer to change and send again, or hear it read. */
export function UserMessageToolbar({ text, sessionID, readOnly }: Props) {
  const [copied, setCopied] = useState(false);
  const setInitialPrompt = useCopilotUIStore((s) => s.setInitialPrompt);
  const { canSpeak, isPlaying, toggle } = useTTSButton({ text, sessionID });
  const plainText = credentialMentionDisplayText(text);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(plainText);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      toast({
        title: "Failed to copy",
        description:
          "Your browser may not support clipboard access, or something went wrong.",
        variant: "destructive",
      });
    }
  }

  return (
    <>
      <ToolbarAction
        label={copied ? "Copied!" : "Copy"}
        icon={copied ? Tick02Icon : Copy02Icon}
        onClick={handleCopy}
      />
      {!readOnly && (
        <ToolbarAction
          label="Edit and send again"
          icon={PencilEdit02Icon}
          onClick={() => setInitialPrompt(plainText)}
        />
      )}
      {canSpeak && (
        <ToolbarAction
          label={isPlaying ? "Stop reading" : "Read aloud"}
          icon={isPlaying ? StopIcon : VolumeHighIcon}
          onClick={toggle}
        />
      )}
    </>
  );
}
