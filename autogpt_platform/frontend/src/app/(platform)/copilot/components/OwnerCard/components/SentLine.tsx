import {
  Alert02Icon,
  Copy01Icon,
  Share01Icon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";
import { useState } from "react";

import type { InvitationCreateResponse } from "@/app/api/__generated__/models/invitationCreateResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { formatInvitationDay } from "@/services/org-team/invitation-words";

interface Props {
  invitation: InvitationCreateResponse;
}

export function SentLine({ invitation }: Props) {
  const { email, expires_at, email_sent } = invitation;
  if (!email_sent) return <NotEmailed invitation={invitation} />;
  return (
    <div role="status" className="flex items-start gap-2">
      <Icon
        icon={Tick02Icon}
        size={16}
        tone="success"
        className="mt-0.5 shrink-0"
      />
      <Text variant="small" tone="secondary" className="min-w-0 break-words">
        {email} is invited. They have until {formatInvitationDay(expires_at)}.
      </Text>
    </div>
  );
}

function NotEmailed({ invitation }: Props) {
  const { toast } = useToast();
  const [isCopied, setIsCopied] = useState(false);
  // A server that doesn't know its frontend's address gives no link, so this
  // app's own address stands in.
  const link =
    invitation.join_url ??
    `${window.location.origin}/org/invite/${invitation.token}`;

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(link);
      setIsCopied(true);
    } catch {
      toast({ title: "Couldn't copy the link", variant: "destructive" });
    }
  }

  // Closing the phone's share sheet rejects, and needs no answer.
  function handleShare() {
    if (!navigator.share) return void handleCopy();
    navigator.share({ url: link }).catch(() => {});
  }

  return (
    <div role="status" className="flex items-center gap-3">
      <div className="flex min-w-0 flex-1 items-start gap-2">
        <Icon
          icon={Alert02Icon}
          size={16}
          tone="warning"
          className="mt-0.5 shrink-0"
        />
        <Text variant="small" tone="body" className="min-w-0 break-words">
          {invitation.email} is invited, but we couldn&apos;t email it. Send the
          link yourself.
        </Text>
      </div>
      <Button
        variant="secondary"
        size="small"
        leadingIcon={isCopied ? Tick02Icon : Share01Icon}
        className="shrink-0 md:hidden"
        onClick={handleShare}
      >
        {isCopied ? "Copied" : "Share link"}
      </Button>
      <Button
        variant="secondary"
        size="small"
        leadingIcon={isCopied ? Tick02Icon : Copy01Icon}
        className="shrink-0 max-md:hidden"
        onClick={handleCopy}
      >
        {isCopied ? "Copied" : "Copy link"}
      </Button>
    </div>
  );
}
