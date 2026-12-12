"use client";

import type { SessionSummaryResponse } from "@/app/api/__generated__/models/sessionSummaryResponse";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import {
  Tooltip,
  TooltipContent,
  TooltipPortal,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { AutopilotAvatar } from "@/components/molecules/AutopilotAvatar/AutopilotAvatar";
import { ExpertIdentityDetails } from "@/components/molecules/ExpertIdentityDetails/ExpertIdentityDetails";
import {
  CollapsibleRoot,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/molecules/Collapsible/Collapsible";
import { SidebarMenu } from "@/components/molecules/Sidebar/Sidebar";
import { cn } from "@/lib/utils";
import {
  ArrowDown01Icon,
  MessageDone01Icon,
  PlusSignIcon,
} from "@hugeicons/core-free-icons";
import Link, { useLinkStatus } from "next/link";
import { type ReactNode, useId, useRef } from "react";
import { useExpertChatGroup } from "./useExpertChatGroup";

// The chevron, the slot the header reserves next to it, and the new-chat link
// that floats over that slot are all one size. On touch widths the slot and
// the link grow to a finger-sized target; the chevron keeps its size.
const CHEVRON_SIZE_CLASS = "size-5";
const NEW_CHAT_SLOT_SIZE_CLASS = "size-5 max-md:size-9";
// Where that slot starts, measured in from the header's right edge: the
// trigger's `px-2` (0.5rem) + the chevron's `size-5` (1.25rem) + the `gap-2`
// between them (0.5rem) = 2.25rem. Change any of the three and this moves.
const NEW_CHAT_LINK_OFFSET_CLASS = "right-9";
// The mark-as-read button floats over a second slot, the same size, just left
// of the new-chat one: its offset plus that slot plus the trigger's `gap-2`
// (2.25rem + 1.25rem + 0.5rem = 4rem, or 2.25rem + 2.25rem + 0.5rem = 5rem at
// touch widths). Without a new-chat link it takes that link's place.
const MARK_READ_OFFSET_CLASS = "right-16 max-md:right-20";

interface Props {
  /** The group's expert; null for Otto's own chats. */
  expertId: string | null;
  label: string;
  role?: string | null;
  avatarUrl: string | null;
  newChatHref: string | null;
  color?: string | null;
  isAutopilot?: boolean;
  /** Every chat in the group, not just the ones loaded. */
  total: number;
  /** The group's newest chats, as the grouped read returned them. */
  previewSessions: SessionSummaryResponse[];
  pinnedSeparately: boolean;
  activeSessionId: string | null;
  /** The group's chats that want the user, loaded or not. */
  attentionCount: number;
  /** The group's chats with an unseen turn, loaded or not. */
  unreadCount: number;
  /** Clears the group's unread and failed chats; absent when it has none. */
  onMarkAllRead?: () => void;
  renderItem: (session: SessionSummaryResponse) => ReactNode;
}

/** One expert's chats, open by default with the newest few, and "Show more"
 *  paging in older ones from the server. A group the user collapses stays
 *  collapsed on this device. */
export function ExpertChatGroup({
  expertId,
  label,
  role,
  avatarUrl,
  newChatHref,
  color,
  isAutopilot,
  total,
  previewSessions,
  pinnedSeparately,
  activeSessionId,
  attentionCount,
  unreadCount,
  onMarkAllRead,
  renderItem,
}: Props) {
  const countID = useId();
  const attentionID = useId();
  const triggerRef = useRef<HTMLButtonElement>(null);
  const {
    isOpen,
    setIsOpen,
    visibleSessions,
    collapsedSessions,
    hasMore,
    isLoadingMore,
    loadFailed,
    showMore,
  } = useExpertChatGroup({
    expertId,
    total,
    previewSessions,
    pinnedSeparately,
    activeSessionId,
    attentionCount,
    unreadCount,
  });

  // The button goes once nothing is left to clear, so focus moves to the
  // group's own button rather than falling back to the page.
  function markAllRead() {
    triggerRef.current?.focus();
    onMarkAllRead?.();
  }

  return (
    <CollapsibleRoot
      open={isOpen}
      onOpenChange={setIsOpen}
      className="group/expert-group"
    >
      {/* The trigger is itself a button, so the new-chat link sits beside it
          and floats over a slot the trigger reserves before the chevron —
          long labels then truncate against the link rather than under it. */}
      <div className="group/expert-header relative mb-1 flex items-center rounded-md hover:bg-surface-hover">
        <CollapsibleTrigger
          ref={triggerRef}
          aria-label={`${label} chats`}
          aria-describedby={
            attentionCount > 0 ? `${countID} ${attentionID}` : countID
          }
          // The size and weight reach ManagedExpertImage's fallback initials (a
          // span that sets its colour, not its size or weight), and the weight
          // ExpertAvatar's initial; every other piece of copy is a toned Text.
          className="flex min-w-0 flex-1 items-center gap-2 rounded-md px-2 py-1 text-left text-body leading-5 font-medium max-md:py-2 max-md:text-body-lg max-md:leading-6"
        >
          <ExpertGroupIdentity
            label={label}
            role={role}
            avatarUrl={avatarUrl}
            color={color}
            isAutopilot={isAutopilot}
            nameAccessory={
              <>
                <SessionCount id={countID} count={total} />
                {attentionCount > 0 && (
                  <AttentionCount id={attentionID} count={attentionCount} />
                )}
              </>
            }
          />
          {onMarkAllRead && (
            <span
              aria-hidden
              className={cn("ml-auto shrink-0", NEW_CHAT_SLOT_SIZE_CLASS)}
            />
          )}
          {newChatHref && (
            <span
              aria-hidden
              className={cn(
                "shrink-0",
                !onMarkAllRead && "ml-auto",
                NEW_CHAT_SLOT_SIZE_CLASS,
              )}
            />
          )}
          {/* Hidden at rest on desktop like the new-chat link, and revealed
              by the same header hover / focus-within so keyboard users see
              it the moment the trigger takes focus. Opacity keeps its slot,
              so nothing shifts. On touch widths it stays visible. */}
          <Icon
            icon={ArrowDown01Icon}
            tone="subtle"
            className={cn(
              "shrink-0 transition-[opacity,transform] duration-200 group-focus-within/expert-header:opacity-100 group-hover/expert-header:opacity-100 group-data-[state=open]/expert-group:rotate-180 motion-reduce:transition-none md:opacity-0",
              CHEVRON_SIZE_CLASS,
              !newChatHref && !onMarkAllRead && "ml-auto",
            )}
          />
        </CollapsibleTrigger>
        {onMarkAllRead && (
          <MarkAllReadButton
            label={label}
            offsetClass={
              newChatHref ? MARK_READ_OFFSET_CLASS : NEW_CHAT_LINK_OFFSET_CLASS
            }
            onClick={markAllRead}
          />
        )}
        {newChatHref && <NewChatLink href={newChatHref} label={label} />}
      </div>

      {!isOpen && collapsedSessions.length > 0 && (
        <GroupBody>
          <SidebarMenu>{collapsedSessions.map(renderItem)}</SidebarMenu>
        </GroupBody>
      )}

      <CollapsibleContent motion="height" className="overflow-hidden">
        <GroupBody>
          <SidebarMenu>{visibleSessions.map(renderItem)}</SidebarMenu>
          {hasMore && (
            <ShowMoreButton
              label={label}
              isLoading={isLoadingMore}
              loadFailed={loadFailed}
              onClick={showMore}
            />
          )}
        </GroupBody>
      </CollapsibleContent>
    </CollapsibleRoot>
  );
}

interface ShowMoreProps {
  label: string;
  isLoading: boolean;
  /** The last read of older chats failed; pressing again retries it. */
  loadFailed: boolean;
  onClick: () => void;
}

function ShowMoreButton({
  label,
  isLoading,
  loadFailed,
  onClick,
}: ShowMoreProps) {
  return (
    <button
      type="button"
      aria-label={
        loadFailed
          ? `Couldn't load more ${label} chats. Try again`
          : `Show more ${label} chats`
      }
      aria-busy={isLoading}
      onClick={onClick}
      className="mt-0.5 flex w-full items-center gap-2 rounded-md px-2 py-1 text-left text-foreground-tertiary hover:bg-surface-hover hover:text-foreground-emphasis max-md:py-2.5"
    >
      <Text
        as="span"
        variant="small"
        weight="medium"
        leading="4"
        narrowSize="body"
        tone="inherit"
      >
        {loadFailed ? "Couldn't load. Try again" : "Show more"}
      </Text>
      {isLoading && <LoadingSpinner size="small" />}
    </button>
  );
}

interface IdentityProps {
  label: string;
  role?: string | null;
  avatarUrl: string | null;
  color?: string | null;
  isAutopilot?: boolean;
  nameAccessory: ReactNode;
}

/** Avatar, name and role of a group header; shared with NewExpertGroup so a
 *  new expert's entry looks the same before and after their first chat. */
export function ExpertGroupIdentity({
  label,
  role,
  avatarUrl,
  color,
  isAutopilot,
  nameAccessory,
}: IdentityProps) {
  return (
    <>
      {isAutopilot ? (
        <AutopilotAvatar size={32} transparent frame="outline" />
      ) : (
        <ExpertAvatar
          name={label}
          avatarUrl={avatarUrl}
          color={color}
          size={32}
          frame="outline"
        />
      )}
      <ExpertIdentityDetails
        isOtto={isAutopilot}
        name={label}
        role={role}
        size="compact"
        areaClassName="opacity-70"
        nameAccessory={nameAccessory}
      />
    </>
  );
}

// The header's description, so a screen reader hears the count after the
// group's name.
function SessionCount({ id, count }: { id: string; count: number }) {
  return (
    <span
      id={id}
      className="shrink-0 rounded-pill bg-surface-active/70 px-1.5 text-caption-sm leading-4.5 font-medium text-foreground-secondary tabular-nums"
    >
      {count}
    </span>
  );
}

function AttentionCount({ id, count }: { id: string; count: number }) {
  return (
    <span className="flex shrink-0 items-center gap-1 rounded-full bg-brand/10 px-1.5 text-caption-sm leading-4.5 font-semibold text-brand tabular-nums">
      <span aria-hidden className="size-1.5 rounded-full bg-brand" />
      <span aria-hidden>{count}</span>
      <span id={id} className="sr-only">{`${count} need attention`}</span>
    </span>
  );
}

interface MarkAllReadButtonProps {
  label: string;
  offsetClass: string;
  onClick: () => void;
}

function MarkAllReadButton({
  label,
  offsetClass,
  onClick,
}: MarkAllReadButtonProps) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          aria-label={`Mark all ${label} chats as read`}
          onClick={onClick}
          className={cn(
            "absolute top-1/2 flex -translate-y-1/2 items-center justify-center rounded-md text-foreground-tertiary transition-opacity group-focus-within/expert-header:opacity-100 group-hover/expert-header:opacity-100 hover:bg-surface-active hover:text-foreground-strong focus-visible:opacity-100 focus-visible:ring-2 focus-visible:ring-foreground-subtle focus-visible:outline-none md:opacity-0",
            NEW_CHAT_SLOT_SIZE_CLASS,
            offsetClass,
          )}
        >
          <Icon icon={MessageDone01Icon} className="size-4 max-md:size-5" />
        </button>
      </TooltipTrigger>
      <TooltipPortal>
        <TooltipContent side="top">Mark all as read</TooltipContent>
      </TooltipPortal>
    </Tooltip>
  );
}

function NewChatLink({ href, label }: { href: string; label: string }) {
  const name = `New chat with ${label}`;

  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Link
          href={href}
          aria-label={name}
          className={cn(
            "absolute top-1/2 flex -translate-y-1/2 items-center justify-center rounded-md text-foreground-tertiary transition-opacity group-focus-within/expert-header:opacity-100 group-hover/expert-header:opacity-100 hover:bg-surface-active hover:text-foreground-strong focus-visible:opacity-100 focus-visible:ring-2 focus-visible:ring-foreground-subtle focus-visible:outline-none md:opacity-0",
            NEW_CHAT_SLOT_SIZE_CLASS,
            NEW_CHAT_LINK_OFFSET_CLASS,
          )}
        >
          <NewChatIcon />
        </Link>
      </TooltipTrigger>
      <TooltipPortal>
        <TooltipContent side="top">{name}</TooltipContent>
      </TooltipPortal>
    </Tooltip>
  );
}

function NewChatIcon() {
  const { pending } = useLinkStatus();

  if (pending) {
    return <LoadingSpinner size="small" tone="muted" className="!size-4" />;
  }

  return <Icon icon={PlusSignIcon} className="size-4 max-md:size-5" />;
}

export function GroupBody({ children }: { children: ReactNode }) {
  return (
    <div
      className={cn(
        "relative ml-[24px] pl-3",
        // A branch to each chat: an elbow from the trunk under the avatar
        // into the row's middle, and the trunk carried on to the next row.
        "[&_[data-sidebar=menu-item]]:before:pointer-events-none [&_[data-sidebar=menu-item]]:before:absolute [&_[data-sidebar=menu-item]]:before:-top-1 [&_[data-sidebar=menu-item]]:before:-left-3 [&_[data-sidebar=menu-item]]:before:h-[calc(50%+0.25rem)] [&_[data-sidebar=menu-item]]:before:w-2.5 [&_[data-sidebar=menu-item]]:before:rounded-bl-lg [&_[data-sidebar=menu-item]]:before:border-b [&_[data-sidebar=menu-item]]:before:border-l [&_[data-sidebar=menu-item]]:before:border-border-strong",
        "[&_[data-sidebar=menu-item]]:after:pointer-events-none [&_[data-sidebar=menu-item]]:after:absolute [&_[data-sidebar=menu-item]]:after:top-1/2 [&_[data-sidebar=menu-item]]:after:bottom-0 [&_[data-sidebar=menu-item]]:after:-left-3 [&_[data-sidebar=menu-item]]:after:border-l [&_[data-sidebar=menu-item]]:after:border-border-strong [&_[data-sidebar=menu-item]:last-child]:after:hidden",
      )}
    >
      {children}
    </div>
  );
}
