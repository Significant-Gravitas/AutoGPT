import { useQuery } from "@tanstack/react-query";
import { useLocalSearchParams } from "expo-router";
import { useLayoutEffect, useRef, useState } from "react";

import { isUploading } from "@/features/chat/attachmentHelpers";
import { PLAN_REQUIRED_MESSAGE } from "@/features/chat/chatErrors";
import { useAttachments } from "@/features/chat/useAttachments";
import { hasAnalyticsKey, track } from "@/lib/analytics/client";
import { readConsent } from "@/lib/analytics/consent";
import { EVENTS } from "@/lib/analytics/rules";
import { chatKeys, getSuggestedPrompts } from "@/lib/api/chat";
import { ApiError } from "@/lib/api/client";
import { expertKeys, listExperts } from "@/lib/api/experts";
import { getHome, homeKeys } from "@/lib/api/home";
import { isSessionGone, signOut } from "@/lib/session";
import { getHeldPrompt, releaseHeldPrompt, useHeldPrompt } from "@/features/promptLink/heldPrompt";

import { areaPrompts } from "./areaPrompts";
import { recipientFromParam } from "./openHome";
import {
  hasExistingWork,
  homeRows,
  inputPlaceholder,
  ottoWording,
} from "./helpers";
import { startChat } from "./startChat";

const LINKED_EXPERT_GONE = "That expert isn't on your team, so this goes to Otto.";

const FALLBACK_PROMPTS = [
  "Plan my week",
  "Draft a follow-up email",
  "Research a topic for me",
  "Sum up a long document",
];

export function useHomeScreen() {
  const [isStarting, setIsStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const params = useLocalSearchParams<{ recipient?: string; at?: string }>();
  // null means Otto.
  const [selectedID, setSelectedID] = useState<string | null>(() =>
    recipientFromParam(params.recipient),
  );
  const selectionVersion = useRef(0);
  useLayoutEffect(() => {
    selectionVersion.current += 1;
  }, [selectedID, params.at]);
  // Home stays mounted, so a later "new chat with this expert" link arrives as
  // new params: pick its recipient once per request.
  const [handledAt, setHandledAt] = useState(params.at);
  if (params.at !== handledAt) {
    setHandledAt(params.at);
    setSelectedID(recipientFromParam(params.recipient));
  }
  // A prompt link (Siri, Shortcuts, any app) picks the recipient and fills
  // the composer once per link; a new key starts the composer afresh with it.
  const linked = useHeldPrompt();
  const files = useAttachments(null);
  const [appliedLinkID, setAppliedLinkID] = useState<number | null>(null);
  const [draft, setDraft] = useState<{ key: number; text: string } | null>(
    null,
  );
  if (linked && linked.id !== appliedLinkID) {
    setAppliedLinkID(linked.id);
    setSelectedID(linked.expertID);
    setDraft({ key: linked.id, text: linked.text });
    files.clear();
    setError(null);
  }
  // Asked once, the first time Home opens after sign-in; Settings changes it later.
  const [asksConsent, setAsksConsent] = useState(
    () => hasAnalyticsKey() && readConsent() === "unset",
  );
  // State lands a render late; the ref stops a second tap in the same frame.
  const isStartingRef = useRef(false);
  const { data } = useQuery({
    queryKey: chatKeys.suggestedPrompts,
    queryFn: getSuggestedPrompts,
  });
  const home = useQuery({ queryKey: homeKeys.dashboard, queryFn: getHome });
  const experts = useQuery({ queryKey: expertKeys.list, queryFn: listExperts });

  const suggested = (data ?? []).filter(Boolean).slice(0, 6).map(ottoWording);
  const team = experts.data ?? [];
  const selected = team.find((expert) => expert.id === selectedID) ?? null;
  const isResolvingLinkedExpert = !!linked?.expertID && selectedID === linked.expertID && !selected;
  // Only a list fetched since the link came in can say the expert has gone.
  const isLinkedExpertGone =
    linked !== null &&
    selectedID !== null &&
    selectedID === linked.expertID &&
    experts.isSuccess &&
    experts.dataUpdatedAt >= linked.at &&
    !selected;
  if (isLinkedExpertGone) {
    setSelectedID(null);
    setError(LINKED_EXPERT_GONE);
  }
  // The suggestions come from what Otto knows about the user's business; an
  // expert gets starters for their own area instead.
  const ottoPrompts = suggested.length > 0 ? suggested : FALLBACK_PROMPTS;
  // A failed refresh keeps the last good answer on screen.
  const dashboard = home.data;
  // What needs you belongs to the whole team, so it shows only with Otto.
  const rows = selected
    ? homeRows({ prompts: areaPrompts(selected) })
    : homeRows({
        attention: dashboard?.attention,
        activeTask: dashboard?.active_tasks[0],
        upcomingTask: dashboard?.upcoming_tasks[0],
        prompts: ottoPrompts,
      });

  function select(expertID: string | null) {
    selectionVersion.current += 1;
    setSelectedID(expertID);
    if (expertID) track(EVENTS.homeTeamMemberClicked, { expert_id: expertID });
  }

  async function refresh() {
    setIsRefreshing(true);
    try {
      await Promise.all([home.refetch(), experts.refetch()]);
    } finally {
      setIsRefreshing(false);
    }
  }

  /**
   * Who a send goes to: null for Otto, undefined when it can't go yet. A
   * "new chat with this expert" link can name someone the team list doesn't
   * have yet (still loading, or cached from before they were hired), so look
   * again rather than send it to Otto.
   */
  async function recipientID() {
    if (selectedID === null || selected) return selected?.id ?? null;
    const asked = selectedID;
    const version = selectionVersion.current;
    const fresh = await experts.refetch();
    if (getHeldPrompt()?.id !== linked?.id || selectionVersion.current !== version) {
      return undefined;
    }
    const found = fresh.data?.find((expert) => expert.id === asked);
    if (found) return found.id;
    if (fresh.isError) {
      setError("Couldn't load your team. Try again.");
    } else if (fresh.data) {
      // Gone from the team. Someone picked meanwhile keeps their place.
      setSelectedID((current) => (current === asked ? null : current));
      setError("That expert isn't on your team any more, so nothing was sent.");
    }
    return undefined;
  }

  async function submit(text: string) {
    if (isStartingRef.current || isResolvingLinkedExpert) return false;
    // A starter row skips the composer's own check, and the send would leave the file behind.
    if (isUploading(files.attachments)) {
      setError("Wait for your files to finish uploading.");
      return false;
    }
    isStartingRef.current = true;
    setIsStarting(true);
    setError(null);
    try {
      const expertID = await recipientID();
      if (expertID === undefined || getHeldPrompt()?.id !== linked?.id) return false;
      await startChat(text, expertID ?? undefined, files.readyFiles);
      if (getHeldPrompt()?.id === linked?.id) {
        files.clear();
        if (linked) releaseHeldPrompt(linked.id);
      }
      return true;
    } catch (caught) {
      if (isSessionGone(caught)) {
        void signOut();
        return false;
      }
      setError(
        caught instanceof ApiError && caught.status === 402
          ? PLAN_REQUIRED_MESSAGE
          : "Couldn't start a chat. Try again.",
      );
      return false;
    } finally {
      isStartingRef.current = false;
      setIsStarting(false);
    }
  }

  return {
    experts: team,
    selected,
    select,
    placeholder: inputPlaceholder(selected, hasExistingWork(dashboard)),
    draft,
    rows,
    hasDashboard: dashboard !== undefined,
    asksConsent,
    answerConsent: () => setAsksConsent(false),
    files,
    isStarting,
    error:
      error ??
      (isResolvingLinkedExpert && experts.isError ? "Couldn't load your team. Pull to refresh." : null),
    isResolvingLinkedExpert,
    isRefreshing,
    refresh,
    submit,
  };
}
