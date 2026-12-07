"use client";

import {
  ArrowDown01Icon,
  BookOpen01Icon,
  Delete02Icon,
  Download04Icon,
  Loading03Icon,
  PencilIcon,
  PinIcon,
  PinOffIcon,
  Share03Icon,
  ComputerIcon,
} from "@hugeicons/core-free-icons";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { ShareChatDialog } from "../../../../sharing/ShareChatDialog";
import { RenameChatDialog } from "./RenameChatDialog";
import { useCopilotUIStore } from "../../../../store";
import { useChatHeaderMenu } from "./useChatHeaderMenu";

interface Props {
  sessionId: string;
}

/** The down arrow beside the thread's name: the open chat's own actions. */
export function ChatHeaderMenu({ sessionId }: Props) {
  const chatPinningEnabled = useGetFlag(Flag.CHAT_PINNING);
  const isLearningEnabled = useGetFlag(Flag.DREAM_SKILL_LEARNING_ENABLED);
  const {
    title,
    isPinned,
    togglePin,
    isRenaming,
    setIsRenaming,
    isSavingName,
    submitRename,
    isExporting,
    exportChat,
    isSharing,
    setIsSharing,
    excludeFromLearning,
    requestDelete,
  } = useChatHeaderMenu(sessionId);
  // A Local PC chat has no cloud computer to open.
  const isComputerAvailable = useCopilotUIStore((s) => s.isComputerAvailable);
  const openComputer = useCopilotUIStore((s) => s.openComputer);

  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button
            variant="ghost"
            size="icon-bar"
            shape="soft"
            withTooltip={false}
            leadingIcon={ArrowDown01Icon}
            aria-label="Chat options"
          />
        </DropdownMenuTrigger>
        <DropdownMenuContent align="start">
          {chatPinningEnabled && (
            <DropdownMenuItem onClick={togglePin}>
              <Icon
                icon={isPinned ? PinOffIcon : PinIcon}
                className="mr-2 h-4 w-4"
              />
              {isPinned ? "Unpin chat" : "Pin chat"}
            </DropdownMenuItem>
          )}
          <DropdownMenuItem onClick={() => setIsRenaming(true)}>
            <Icon icon={PencilIcon} className="mr-2 h-4 w-4" />
            Rename
          </DropdownMenuItem>
          <DropdownMenuItem
            onClick={exportChat}
            onSelect={(event) => {
              if (isExporting) event.preventDefault();
            }}
            disabled={isExporting}
          >
            <Icon
              icon={isExporting ? Loading03Icon : Download04Icon}
              spin={isExporting}
              className="mr-2 h-4 w-4"
            />
            {isExporting ? "Exporting…" : "Export chat"}
          </DropdownMenuItem>
          <DropdownMenuItem onClick={() => setIsSharing(true)}>
            <Icon icon={Share03Icon} className="mr-2 h-4 w-4" />
            Share chat
          </DropdownMenuItem>
          {isComputerAvailable && (
            <DropdownMenuItem onClick={openComputer}>
              <Icon icon={ComputerIcon} className="mr-2 h-4 w-4" />
              Open computer
            </DropdownMenuItem>
          )}
          {isLearningEnabled && (
            <DropdownMenuItem onClick={excludeFromLearning}>
              <Icon icon={BookOpen01Icon} className="mr-2 h-4 w-4" />
              Exclude from learning
            </DropdownMenuItem>
          )}
          <DropdownMenuItem onClick={requestDelete} tone="error-strong">
            <Icon icon={Delete02Icon} className="mr-2 h-4 w-4" />
            Delete chat
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>

      {isRenaming && (
        <RenameChatDialog
          title={title}
          isSaving={isSavingName}
          onSubmit={submitRename}
          onCancel={() => setIsRenaming(false)}
        />
      )}
      {isSharing && (
        <ShareChatDialog
          sessionId={sessionId}
          open
          onOpenChange={(next) => {
            if (!next) setIsSharing(false);
          }}
        />
      )}
    </>
  );
}
