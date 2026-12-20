"use client";

import { Page } from "@/app/(platform)/pages/components/Page/Page";
import { useListPages } from "@/app/api/__generated__/endpoints/pages/pages";
import { okData } from "@/app/api/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import type { ToolUIPart } from "ai";
import { useState } from "react";
import { ArtifactCard } from "../ArtifactCard/ArtifactCard";
import {
  pageArtifactRef,
  pagesOpenIn,
} from "../ChatMessagesContainer/pageLinks";
import { useCopilotChatActions } from "../CopilotChatActionsProvider/useCopilotChatActions";
import { GenericTool } from "../GenericTool/GenericTool";
import {
  APPLY_MESSAGE,
  clippedNote,
  DISCARD_MESSAGE,
  isOutdated,
  parsePageOutput,
} from "./helpers";

interface Props {
  part: ToolUIPart;
  canAct: boolean;
  isCurrentlyStreaming?: boolean;
}

export function DesignPage({ part, canAct, isCurrentlyStreaming }: Props) {
  const { onSend, chatSurface } = useCopilotChatActions();
  const [isSent, setIsSent] = useState(false);
  const output = parsePageOutput(part);
  const stored = useListPages({
    query: { enabled: Boolean(output && !output.saved), select: okData },
  });

  if (!output) {
    const isPending =
      part.state === "input-streaming" || part.state === "input-available";
    if (isPending && isCurrentlyStreaming) {
      return <Skeleton className="my-2 h-48 w-full rounded-2xl" />;
    }
    return <GenericTool part={part} />;
  }

  const outdated =
    !output.saved &&
    isOutdated(output.page, output.session_id, stored.data?.pages);
  // A shared chat's viewer can't open the owner's page, so it's drawn here instead.
  const opensInPanel = Boolean(
    output.saved && output.page.id && pagesOpenIn(chatSurface),
  );

  function send(message: string) {
    if (!canAct || isSent || outdated) return;
    setIsSent(true);
    void onSend(message);
  }

  return (
    <div
      className="my-3 flex w-full min-w-0 flex-col gap-3 rounded-2xl bg-surface-muted p-4"
      data-testid="page-card"
    >
      <Text
        variant="small"
        weight="medium"
        tone="secondary"
        transform="uppercase"
        tracking="caps"
      >
        {output.saved ? "Page saved" : "Page preview"}
      </Text>
      {opensInPanel ? null : <Page page={output.page} />}
      {!opensInPanel && output.clipped ? (
        <Text variant="body" tone="secondary">
          {clippedNote(!output.saved && !outdated)}
        </Text>
      ) : null}
      {outdated ? (
        <Text variant="body" tone="secondary" role="status">
          A newer version of this page exists, so this preview can&apos;t be
          applied.
        </Text>
      ) : null}
      {opensInPanel && output.page.id ? (
        <ArtifactCard
          artifact={pageArtifactRef(output.page.id, output.page.title)}
        />
      ) : !output.saved && !outdated ? (
        <div className="flex gap-2">
          <Button
            size="small"
            disabled={!canAct || isSent}
            onClick={() => send(APPLY_MESSAGE)}
          >
            Apply
          </Button>
          <Button
            size="small"
            variant="outline"
            disabled={!canAct || isSent}
            onClick={() => send(DISCARD_MESSAGE)}
          >
            Discard
          </Button>
        </div>
      ) : null}
    </div>
  );
}
