import { useRef, useState } from "react";
import { expertKey } from "./helpers";
import type {
  HomeTaskCardView,
  HomeTaskExpertView,
  HomeTasksView,
} from "./types";
import type { HomeTasksCallbacks } from "./handlerTypes";

/** The Expert sheet, the finished-work sheet and the scheduled sheet. They
 *  open from state, not from a trigger, so each one remembers what opened
 *  it and gives focus back to it on close. */
export function useHomeSheets(
  view: HomeTasksView,
  open: HomeTaskCardView[],
  callbacks: HomeTasksCallbacks,
) {
  const [memberKey, setMemberKey] = useState<string | null>(null);
  const [isFinishedOpen, setIsFinishedOpen] = useState(false);
  const [isScheduledOpen, setIsScheduledOpen] = useState(false);
  const opener = useRef<HTMLElement | null>(null);
  // "Message Max" closes the sheet first: the composer it focuses sits
  // behind the sheet, so it is addressed once the sheet has gone.
  const messageOnClose = useRef<{ expertId: string | null } | null>(null);

  const member =
    view.team.find((item) => expertKey(item.expert) === memberKey) ?? null;
  const ofMember = <T extends { expert: HomeTaskExpertView }>(items: T[]) =>
    items.filter((item) => expertKey(item.expert) === memberKey);

  function remember(from: HTMLElement | null | undefined) {
    opener.current = from ?? null;
  }

  function openMember(expert: HomeTaskExpertView, from?: HTMLElement | null) {
    remember(from);
    setMemberKey(expertKey(expert));
    callbacks.onOpenExpert?.(expert.id);
  }

  function openFinished(from?: HTMLElement | null) {
    remember(from);
    setIsFinishedOpen(true);
    callbacks.onOpenFinished?.();
  }

  function openScheduled(from?: HTMLElement | null) {
    remember(from);
    setIsScheduledOpen(true);
  }

  function messageMember() {
    if (!member) return;
    messageOnClose.current = { expertId: member.expert.id };
    setMemberKey(null);
  }

  /** For a sheet's `onCloseAutoFocus`: Radix has no trigger to go back to. */
  function giveFocusBack(event: Event) {
    event.preventDefault();
    const message = messageOnClose.current;
    messageOnClose.current = null;
    if (message && callbacks.onMessageExpert) {
      callbacks.onMessageExpert(message.expertId);
      return;
    }
    if (opener.current?.isConnected) opener.current.focus();
  }

  return {
    member,
    memberCards: ofMember(open),
    memberScheduled: ofMember(view.scheduled),
    memberFinished: ofMember(view.finished),
    openMember,
    closeMember: () => setMemberKey(null),
    messageMember,
    isFinishedOpen,
    setIsFinishedOpen,
    openFinished,
    isScheduledOpen,
    setIsScheduledOpen,
    openScheduled,
    giveFocusBack,
  };
}
