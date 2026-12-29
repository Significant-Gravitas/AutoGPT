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
}

// A phone shares the link, where it can; a computer copies it.
export function ShareLinkButton({
  sent,
  orgName,
  variant,
  size = "large",
}: Props) {
  const canShare =
    !isLargeScreen(useBreakpoint()) && typeof navigator.share === "function";
  return (
    <Button
      variant={variant}
      size={size}
      leadingIcon={canShare ? Share03Icon : Copy01Icon}
      onClick={() =>
        canShare ? shareLink(sent, orgName) : copyLink(sent.link)
      }
    >
      {canShare ? "Share link" : "Copy link"}
    </Button>
  );
}
