"use client";

import { useState } from "react";
import {
  getGetV2GetChatShareStateQueryKey,
  useGetV2GetChatShareState,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { Button } from "@/components/atoms/Button/Button";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { chatShareUrl } from "@/lib/share/routes";
import { Copy01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { AttentionCard } from "@/components/organisms/AttentionCard/AttentionCard";

interface Props {
  sessionId: string;
  /** The chat's own, whichever organization is open. */
  organizationId: string | null;
  teamId: string | null;
}

export function SharedChatNotice({ sessionId, organizationId, teamId }: Props) {
  const { toast } = useToast();
  const [copied, setCopied] = useState(false);
  const { data: shareState } = useGetV2GetChatShareState(sessionId, {
    query: {
      // The same entry the share dialog reads and refreshes.
      queryKey: getTeamScopedQueryKey(
        getGetV2GetChatShareStateQueryKey(sessionId),
        organizationId,
        teamId,
      ),
      select: (res) => (res.status === 200 ? res.data : undefined),
    },
    request: getTenantRequestInit(organizationId, teamId),
  });

  if (!shareState?.is_shared || !shareState.share_token) return null;

  const shareUrl = chatShareUrl(shareState.share_token);

  async function copyShareUrl() {
    try {
      await navigator.clipboard.writeText(shareUrl);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      toast({
        title: "Failed to copy link",
        variant: "destructive",
      });
    }
  }

  return (
    <AttentionCard.Root
      variant="warning-outline"
      density="cozy"
      className="mb-2"
    >
      <AttentionCard.Row align="center" justify="between">
        <span className="font-medium">This chat is shared</span>
        <Button
          size="small"
          variant="secondary"
          onClick={copyShareUrl}
          leftIcon={
            copied ? (
              <Icon icon={Tick02Icon} size={14} />
            ) : (
              <Icon icon={Copy01Icon} size={14} />
            )
          }
        >
          {copied ? "Copied" : "Copy link"}
        </Button>
      </AttentionCard.Row>
    </AttentionCard.Root>
  );
}
