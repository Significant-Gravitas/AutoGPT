"use client";

import { ChatOriginIcon } from "@/app/(platform)/copilot/components/ChatOriginIcon/ChatOriginIcon";
import { resolvePlatformLogo } from "@/app/(platform)/copilot/components/ChatOriginIcon/platformLogos";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import {
  SidebarMenuAction,
  SidebarMenuButton,
  SidebarMenuItem,
  useSidebar,
} from "@/components/molecules/Sidebar/Sidebar";
import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import { Text } from "@/components/atoms/Text/Text";
import {
  Tooltip,
  TooltipContent,
  TooltipPortal,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import Link, { useLinkStatus } from "next/link";
import { memo, useRef } from "react";
import {
  AlertCircleIcon,
  BookOpen01Icon,
  BubbleChatQuestionIcon,
  Delete02Icon,
  Download04Icon,
  Loading03Icon,
  MoreHorizontalIcon,
  PencilIcon,
  PinIcon,
  PinOffIcon,
  Share03Icon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { isKey } from "@/lib/keyboard";
import { cn } from "@/lib/utils";
import type { ChatAttention } from "../../helpers";

interface Session {
  id: string;
  title?: string | null;
  source_platform?: string | null;
  is_processing?: boolean | null;
  is_pinned?: boolean | null;
  created_at?: string | null;
  updated_at: string;
}

// Hovering a chat this long shows its full title and date.
const DETAILS_DELAY = 500;

function formatChatDate(value: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  const sameYear = date.getFullYear() === new Date().getFullYear();
  return date.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    year: sameYear ? undefined : "numeric",
  });
}

interface Props {
  session: Session;
  attention?: ChatAttention | null;
  isActive: boolean;
  isEditing: boolean;
  editingTitle: string;
  onEditingTitleChange: (value: string) => void;
  onSubmitRename: (id: string) => void;
  onCancelRename: () => void;
  isExporting: boolean;
  isDeleting: boolean;
  chatPinningEnabled: boolean;
  onPin: (id: string, isPinned: boolean) => void;
  onRename: (id: string, title: string | null | undefined) => void;
  onExport: (id: string, title: string | null | undefined) => void;
  onShare: (id: string) => void;
  isLearningEnabled: boolean;
  onExcludeFromLearning: (id: string) => void;
  onDelete: (id: string, title: string | null | undefined) => void;
}

// Rendered inside the <Link>, so useLinkStatus reports that link's pending
// navigation — mirrors the loader on the main sidebar nav links.
function ChatLinkLoader() {
  const { pending } = useLinkStatus();

  if (!pending) return null;

  return (
    <LoadingSpinner
      size="small"
      tone="muted"
      className="ml-auto !size-4 shrink-0"
    />
  );
}

const ATTENTION_LABELS: Record<ChatAttention, string> = {
  needs_you: "Needs you",
  error: "Stopped with an error",
  unread: "Unread",
};

// Sits in the spinner's slot, so a chat shows one marker at a time.
function AttentionMarker({ attention }: { attention: ChatAttention }) {
  const label = ATTENTION_LABELS[attention];

  if (attention === "unread") {
    return (
      <span
        role="img"
        aria-label={label}
        className="flex size-4 shrink-0 items-center justify-center"
      >
        <span className="size-2 rounded-full bg-brand" />
      </span>
    );
  }

  return (
    <Icon
      icon={
        attention === "needs_you" ? BubbleChatQuestionIcon : AlertCircleIcon
      }
      role="img"
      aria-label={label}
      tone={attention === "needs_you" ? "warning" : "error"}
      className="size-4 shrink-0"
    />
  );
}

// Memoised: the list hands every row the same shared callbacks (taking the
// session id), so a list refetch only re-renders rows whose session changed.
export const RecentChatItem = memo(function RecentChatItem({
  session,
  attention,
  isActive,
  isEditing,
  editingTitle,
  onEditingTitleChange,
  onSubmitRename,
  onCancelRename,
  isExporting,
  isDeleting,
  chatPinningEnabled,
  onPin,
  onRename,
  onExport,
  onShare,
  isLearningEnabled,
  onExcludeFromLearning,
  onDelete,
}: Props) {
  const title = session.title || "Untitled chat";
  const { isMobile } = useSidebar();
  const hasPlatformLogo = !!resolvePlatformLogo(session.source_platform);

  // Enter and Escape both blur the input, which would otherwise trigger a
  // second (or contradictory) submit via onBlur. This flag lets onBlur skip
  // the submit when the key handler already resolved the edit.
  const skipBlurSubmitRef = useRef(false);

  if (isEditing) {
    return (
      <SidebarMenuItem>
        <input
          autoFocus
          aria-label="Rename chat"
          value={editingTitle}
          onChange={(e) => onEditingTitleChange(e.target.value)}
          onKeyDown={(e) => {
            if (isKey(e, "Enter")) {
              e.preventDefault();
              skipBlurSubmitRef.current = true;
              onSubmitRename(session.id);
              e.currentTarget.blur();
            } else if (isKey(e, "Escape")) {
              e.preventDefault();
              skipBlurSubmitRef.current = true;
              onCancelRename();
              e.currentTarget.blur();
            }
          }}
          onBlur={() => {
            if (skipBlurSubmitRef.current) {
              skipBlurSubmitRef.current = false;
              return;
            }
            onSubmitRename(session.id);
          }}
          className="w-full rounded-md border border-border-strong bg-surface px-2 py-1 text-body leading-5 text-foreground-emphasis outline-none focus:border-brand focus:ring-1 focus:ring-brand max-md:py-2 max-md:text-body-lg max-md:leading-6"
        />
      </SidebarMenuItem>
    );
  }

  const chatLink = (
    <SidebarMenuButton
      asChild
      isActive={isActive}
      variant="chat"
      className="max-md:h-11"
    >
      <Link href={`/home?sessionId=${session.id}`}>
        {/* A running turn can be waiting on an approval, so needing the
            user outranks the spinner. */}
        {attention === "needs_you" ? (
          <AttentionMarker attention={attention} />
        ) : session.is_processing ? (
          <LoadingSpinner
            size="small"
            tone="brand-strong"
            className="size-4 shrink-0"
          />
        ) : attention ? (
          <AttentionMarker attention={attention} />
        ) : hasPlatformLogo ? (
          // The logo is a little smaller than the slot; centred in it, so
          // its title lines up with the rest.
          <span className="flex size-4 shrink-0 items-center justify-center">
            <ChatOriginIcon sourcePlatform={session.source_platform} />
          </span>
        ) : (
          // Holds the marker's slot, so every title starts at the same place.
          <span aria-hidden className="size-4 shrink-0" />
        )}
        <span
          className={cn(
            "flex min-w-0",
            attention && "font-semibold text-foreground-emphasis",
          )}
        >
          <OverflowText value={title} overflow="fade" tooltip={false} inherit />
        </span>
        <ChatLinkLoader />
      </Link>
    </SidebarMenuButton>
  );

  return (
    <SidebarMenuItem>
      {/* Tooltips never show on a phone, and one per chat slows the sheet. */}
      {isMobile ? (
        chatLink
      ) : (
        <Tooltip delayDuration={DETAILS_DELAY}>
          <TooltipTrigger asChild>{chatLink}</TooltipTrigger>
          <TooltipPortal>
            <TooltipContent variant="card" side="right" sideOffset={12}>
              <Text variant="body" as="p" tone="base" className="break-words">
                {title}
              </Text>
              <Text variant="small" as="p" tone="muted">
                {formatChatDate(session.created_at ?? session.updated_at)}
              </Text>
            </TooltipContent>
          </TooltipPortal>
        </Tooltip>
      )}

      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <SidebarMenuAction
            showOnHover
            aria-label="Chat actions"
            className="max-md:!top-1.5 max-md:w-8 max-md:[&>svg]:size-5"
          >
            <Icon icon={MoreHorizontalIcon} tone="emphasis-soft" />
          </SidebarMenuAction>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          {chatPinningEnabled && (
            <DropdownMenuItem
              onClick={() => onPin(session.id, !!session.is_pinned)}
            >
              {session.is_pinned ? (
                <Icon icon={PinOffIcon} className="mr-2 h-4 w-4" />
              ) : (
                <Icon icon={PinIcon} className="mr-2 h-4 w-4" />
              )}
              {session.is_pinned ? "Unpin chat" : "Pin chat"}
            </DropdownMenuItem>
          )}
          <DropdownMenuItem onClick={() => onRename(session.id, session.title)}>
            <Icon icon={PencilIcon} className="mr-2 h-4 w-4" />
            Rename
          </DropdownMenuItem>
          <DropdownMenuItem
            onClick={() => onExport(session.id, session.title)}
            onSelect={(e) => {
              if (isExporting) e.preventDefault();
            }}
            disabled={isExporting}
          >
            {isExporting ? (
              <Icon icon={Loading03Icon} spin className="mr-2 h-4 w-4" />
            ) : (
              <Icon icon={Download04Icon} className="mr-2 h-4 w-4" />
            )}
            {isExporting ? "Exporting…" : "Export chat"}
          </DropdownMenuItem>
          <DropdownMenuItem onClick={() => onShare(session.id)}>
            <Icon icon={Share03Icon} className="mr-2 h-4 w-4" />
            Share chat
          </DropdownMenuItem>
          {isLearningEnabled && (
            <DropdownMenuItem onClick={() => onExcludeFromLearning(session.id)}>
              <Icon icon={BookOpen01Icon} className="mr-2 h-4 w-4" />
              Exclude from learning
            </DropdownMenuItem>
          )}
          <DropdownMenuItem
            onClick={() => onDelete(session.id, session.title)}
            disabled={isDeleting}
            tone="error-strong"
          >
            <Icon icon={Delete02Icon} className="mr-2 h-4 w-4" />
            Delete chat
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </SidebarMenuItem>
  );
});
