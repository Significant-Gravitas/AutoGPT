import { useQuery } from "@tanstack/react-query";
import { useLocalSearchParams } from "expo-router";
import { useRef, useState } from "react";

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
import { clearHomeDraft, homeDraftFor, type HomeDraft } from "./homeDraft";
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
  const linked = useHeldPrompt();
  // A share the share sheet couldn't send lands here to finish.
  const [draft, setDraft] = useState<Draft | null>(() => shareDraftFor(params.at));
  // No chat exists until the first send, so files upload to the workspace.
  const files = useAttachments(null, draft?.files);
  const [appliedLinkID, setAppliedLinkID] = useState<number | null>(null);
  // Home stays mounted, so a later "new chat with this expert" link arrives as
  // new params: pick its recipient once per request.
  const [handledAt, setHandledAt] = useState(params.at);
  if (params.at !== handledAt) {
    setHandledAt(params.at);
    setSelectedID(recipientFromParam(params.recipient));
    const next = shareDraftFor(params.at);
    if (next) {
      setDraft(next);
      files.replace(next.files);
    } else if (draft) {
      setDraft(null);
      files.clear();
    }
  }
  // A prompt link (Siri, Shortcuts, any app) picks the recipient and fills
  // the composer once per link; a new key starts the composer afresh with it.
  if (linked && linked.id !== appliedLinkID) {
    setAppliedLinkID(linked.id);
    setSelectedID(linked.expertID);
    setDraft({ key: `link-${linked.id}`, text: linked.text, files: [], linkID: linked.id });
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
  const isLinkedSelection = linked !== null && selectedID !== null && selectedID === linked.expertID;
  const hasFreshRoster =
    experts.isSuccess && !experts.isFetching && experts.dataUpdatedAt >= (linked?.at ?? 0);
  const isResolvingRecipient =
    selectedID !== null && (!selected || (isLinkedSelection && !hasFreshRoster));
  // Only a list fetched since the link came in can say the expert has gone.
  const isLinkedExpertGone = isLinkedSelection && hasFreshRoster && !selected;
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

  async function submit(text: string) {
    if (isStartingRef.current || isResolvingRecipient || getHeldPrompt()?.id !== linked?.id) {
      return false;
    }
    // A starter row skips the composer's own check, and the send would leave the file behind.
    if (isUploading(files.attachments)) {
      setError("Wait for your files to finish uploading.");
      return false;
    }
    isStartingRef.current = true;
    setIsStarting(true);
    setError(null);
    try {
      await startChat(text, selected?.id, files.readyFiles);
      files.clearSubmitted();
      if (linked && getHeldPrompt()?.id === linked.id) releaseHeldPrompt(linked.id);
      if (draft?.shareAt) clearHomeDraft(draft.shareAt);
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
    draft: draft && { key: draft.key, text: draft.text, linkID: draft.linkID },
    rows,
    hasDashboard: dashboard !== undefined,
    asksConsent,
    answerConsent: () => setAsksConsent(false),
    files,
    isStarting,
    error:
      error ??
      (isResolvingRecipient && experts.isError ? "Couldn't load your team. Pull to refresh." : null),
    isResolvingRecipient,
    isRefreshing,
    refresh,
    submit,
  };
}

interface Draft {
  key: string;
  text: string;
  files: HomeDraft["files"];
  /** The prompt link it came from. */
  linkID?: number;
  /** The Home request a share's draft came with. */
  shareAt?: string;
}

function shareDraftFor(at: string | undefined): Draft | null {
  const draft = homeDraftFor(at);
  return draft && at ? { key: `share-${at}`, ...draft, shareAt: at } : null;
}
