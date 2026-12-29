"use client";

import { Copy01Icon, Share03Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";

import { copyLink, shareLink, type SentInvitation } from "../invitationLink";

interface Props {
  sent: SentInvitation;
  orgName: string;
  variant: "primary" | "secondary";
  size?: "small" | "large";
  onFailed?: () => void;
}

// A phone shares the link, where it can; a computer copies it.
export function ShareLinkButton({
  sent,
  orgName,
  variant,
  size = "large",
  onFailed,
}: Props) {
  const canShare =
    !isLargeScreen(useBreakpoint()) && typeof navigator.share === "function";

  async function handleClick() {
    const isDone = canShare
      ? await shareLink(sent, orgName)
      : await copyLink(sent.link);
    if (!isDone) onFailed?.();
  }

  return (
    <Button
      variant={variant}
      size={size}
      leadingIcon={canShare ? Share03Icon : Copy01Icon}
      onClick={handleClick}
    >
      {canShare ? "Share link" : "Copy link"}
    </Button>
  );
}
