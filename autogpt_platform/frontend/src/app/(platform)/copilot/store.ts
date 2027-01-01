import { Key, storage } from "@/services/storage/local-storage";
import { create } from "zustand";
import type { WorkspaceAttachment } from "./helpers/workspaceAttachments";
import {
  clearContentCache,
  forgetArtifactContent,
} from "./components/ArtifactPanel/components/useArtifactContent";
import { parseSessionIDs } from "./helpers";

export interface DeleteTarget {
  id: string;
  title: string | null | undefined;
  organizationId: string | null;
  teamId: string | null;
}

/**
 * A single workspace artifact surfaced in the copilot chat.
 *
 * Rendered by `ArtifactCard` (inline) and `ArtifactPanel` (preview pane).
 * Typically extracted from `workspace://<id>` URIs in assistant text parts
 * or from `FileUIPart` attachments; see `getMessageArtifacts` in
 * `ChatMessagesContainer/helpers.ts`.
 */
/** The expert an ``ExpertChangeCard`` opens in the panel — a hire/raise
 *  preview or the teammate it became. Not a file: no fetch, copy or
 *  download; the panel renders the charter straight from this. */
export interface ExpertArtifact {
  id: string | null;
  kind: "hire" | "raise" | "update" | null;
  name: string;
  role: string | null;
  jobTitle?: string | null;
  color: string | null;
  tagline: string | null;
  about: string | null;
  boundaries: string | null;
  voicePreferences: string | null;
  weeklyBudget: number | null;
  avatarUrl: string | null;
  applied: boolean;
}

export interface ArtifactRef {
  /** Workspace file ID (matches the backend `WorkspaceFile.id`). */
  id: string;
  /** Human-visible filename, used as both title and download filename. */
  title: string;
  /** MIME type if known (from backend metadata or `workspace://id#mime`). */
  mimeType: string | null;
  /**
   * Fully-qualified URL the preview/download code will fetch from. Today
   * this is always the same-origin proxy path
   * `/api/proxy/api/workspace/files/{id}/download`.
   */
  sourceUrl: string;
  /**
   * Who produced the artifact — drives the origin badge color in
   * `ArtifactPanelHeader`. Derived from the emitting message's role.
   */
  origin: "agent" | "user-upload";
  /** Size in bytes if known — used by `classifyArtifact` for size gating. */
  sizeBytes?: number;
  /** Set when the ref is an expert rather than a workspace file. */
  expert?: ExpertArtifact;
  /** Set once Otto has overwritten the file: the id it had when the panel first
   *  showed it. Versions sharing this are one document to the panel: same place
   *  on the page, same source view. */
  documentId?: string;
  organizationId?: string | null;
  teamId?: string | null;
}

interface ArtifactTenantScope {
  organizationId: string | null;
  teamId: string | null;
}

/** The live desktop behind a chat, as `start_desktop` reports it. */
export interface DesktopStreamRef {
  url: string;
  sandbox_id: string;
  provider: string;
}

/** Which face the side panel shows: the artifact preview or the computer. */
export type ArtifactPanelMode = "artifact" | "computer";

interface ArtifactPanelState {
  isOpen: boolean;
  activeArtifact: ArtifactRef | null;
  history: ArtifactRef[];
  activeTab: ContextPanelTab;
  /** Preview that was showing when the panel last closed — the sidebar
   *  toggle restores it on reopen instead of landing on the tabs view. */
  lastArtifact: ArtifactRef | null;
  mode: ArtifactPanelMode;
  /** Stream of the desktop most recently started in this chat, if any. */
  computer: DesktopStreamRef | null;
  /** The computer face is open even with no artifact preview behind it. */
  isComputerOpen: boolean;
}

export const DEFAULT_PANEL_WIDTH = 432; // context panel default (352 + 80)
export const DEFAULT_ARTIFACT_PANEL_WIDTH = 640;
export const MIN_CONTEXT_PANEL_WIDTH = 280;
export const MAX_CONTEXT_PANEL_WIDTH = 600;
export const MIN_ARTIFACT_PANEL_WIDTH = 400;
/** Space kept for the chat + rail when sizing a side panel (drag clamp and viewport clamp). */
export const PANEL_RESERVED_WIDTH = 440;

/** Per-request model tier. 'standard' = current default; 'advanced' = highest-capability. */
export type CopilotLlmModel = "standard" | "advanced";

export type CopilotLlmAuthSelection =
  | { authProvider: "platform"; credentialId: null }
  | { authProvider: "codex"; credentialId: string }
  | { authProvider: "microsoft_365_copilot"; credentialId: string }
  | { authProvider: "xai"; credentialId: string };

/** Context panel tab, each docked on the right: the chat's files, the
 *  artifacts library, or the chat's expert's integrations. */
export type ContextPanelTab = "files" | "artifacts" | "integrations";

/** The expert whose files and integrations the context panel lists. */
export interface ContextPanelExpert {
  id: string;
  name: string;
}

/** A folder picked after the first one. Each is picked in a browse of its
 *  own, since the folder picker starts a new browse every time it opens. */
export interface ExtraFolder {
  browseID: string;
  directoryRef: string;
  displayPath: string;
}

/** The most folders one chat can use, the first included. */
export const MAX_CHAT_FOLDERS = 4;

export type NewChatExecutionTarget =
  | { kind: "cloud" }
  | {
      kind: "local";
      machineID: string | null;
      machineLabel: string | null;
      connectionID: string | null;
      browseID: string | null;
      directoryRef: string | null;
      displayPath: string | null;
      extraFolders?: ExtraFolder[];
    };

const isClient = typeof window !== "undefined";

function getPersistedOpen(): boolean {
  if (!isClient) return false;
  return storage.get(Key.COPILOT_CONTEXT_PANEL_OPEN) === "true";
}

export function getPersistedNotificationsEnabled(): boolean {
  return (
    isClient &&
    storage.get(Key.COPILOT_NOTIFICATIONS_ENABLED) === "true" &&
    typeof Notification !== "undefined" &&
    Notification.permission === "granted"
  );
}

export function hasStoredNotificationsOn(): boolean {
  return isClient && storage.get(Key.COPILOT_NOTIFICATIONS_ENABLED) === "true";
}

// A stored "false" is an off the user chose (an off the browser forced, a
// revoked permission, removes the key instead), so it counts like dismissing
// the turn-on banner.
export function getPersistedNotificationBannerDismissed(): boolean {
  return (
    isClient &&
    (storage.get(Key.COPILOT_NOTIFICATION_BANNER_DISMISSED) === "true" ||
      storage.get(Key.COPILOT_NOTIFICATIONS_ENABLED) === "false")
  );
}

function getPersistedTab(): ContextPanelTab {
  if (!isClient) return "files";
  const saved = storage.get(Key.COPILOT_CONTEXT_PANEL_TAB);
  // Anything else (including a "progress" tab persisted by the retired
  // sidebar) falls back to the files card.
  return saved === "artifacts" ? saved : "files";
}

function clampWidth(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function getPersistedContextWidth(): number {
  if (!isClient) return DEFAULT_PANEL_WIDTH;
  const raw = Number(storage.get(Key.COPILOT_CONTEXT_PANEL_WIDTH));
  return Number.isFinite(raw) && raw > 0
    ? clampWidth(raw, MIN_CONTEXT_PANEL_WIDTH, MAX_CONTEXT_PANEL_WIDTH)
    : DEFAULT_PANEL_WIDTH;
}

function getPersistedArtifactWidth(): number {
  if (!isClient) return DEFAULT_ARTIFACT_PANEL_WIDTH;
  const raw = Number(storage.get(Key.COPILOT_ARTIFACT_PANEL_WIDTH));
  return Number.isFinite(raw) && raw >= MIN_ARTIFACT_PANEL_WIDTH
    ? raw
    : DEFAULT_ARTIFACT_PANEL_WIDTH;
}

const widthPersistTimers: Record<string, ReturnType<typeof setTimeout>> = {};
function scheduleWidthPersist(key: Key, value: number) {
  if (!isClient) return;
  const existing = widthPersistTimers[key];
  if (existing) clearTimeout(existing);
  widthPersistTimers[key] = setTimeout(() => {
    storage.set(key, String(Math.round(value)));
    delete widthPersistTimers[key];
  }, 200);
}

function persistCompletedSessions(ids: Set<string>) {
  if (!isClient) return;
  try {
    if (ids.size === 0) {
      storage.clean(Key.COPILOT_COMPLETED_SESSIONS);
    } else {
      storage.set(Key.COPILOT_COMPLETED_SESSIONS, JSON.stringify([...ids]));
    }
  } catch {
    // Keep in-memory state authoritative if persistence is unavailable
  }
}

export interface RefusedMessage {
  text: string;
  attachments: WorkspaceAttachment[];
  /** What the server refused it with, whose reason the chat shows. */
  error?: Error;
}

interface CopilotUIState {
  /** Prompt extracted from URL hash (e.g. /copilot#prompt=...) for input prefill. */
  initialPrompt: string | null;
  setInitialPrompt: (prompt: string | null) => void;

  /** Text of a message that never went out. Unlike `initialPrompt`, the
   *  composer adds it to whatever the user has typed since. */
  recoveredDraft: string | null;
  restoreDraft: (text: string) => void;
  clearRecoveredDraft: () => void;

  /** Messages that didn't go out, by chat, oldest first, until that chat's box
   *  takes them back (`useRefusedMessage`). */
  refusedMessages: Record<string, RefusedMessage[]>;
  giveBackRefused: (sessionId: string, message: RefusedMessage) => void;
  /** Takes the `count` oldest. */
  takeRefused: (sessionId: string, count: number) => void;

  /** Says where the message behind a chat's error went. */
  givenBack: { error: Error; sentence: string } | null;
  noteGivenBack: (givenBack: { error: Error; sentence: string }) => void;

  /**
   * Bumped every time the composer actually sends a message. Chain action
   * cards draft into the input rather than sending themselves, so this is
   * how they learn their drafted message went out.
   */
  sentMessageCount: number;
  notifyMessageSent: () => void;

  /**
   * Expert ids whose latest thread was already adopted via a
   * /copilot?expertId= deep link this page load. Lives here — not in
   * useChatSession refs — because the chat host remounts on every sessionId
   * change (CopilotPage keys the subtree), wiping hook refs; a wiped latch
   * made "New Chat" bounce straight back into the adopted thread.
   */
  adoptedExpertThreads: Set<string>;
  markExpertThreadAdopted: (expertId: string) => void;

  contextPanelWidth: number;
  artifactPanelWidth: number;
  setContextPanelWidth: (width: number) => void;
  setArtifactPanelWidth: (width: number) => void;

  sessionToDelete: DeleteTarget | null;
  setSessionToDelete: (target: DeleteTarget | null) => void;

  isDrawerOpen: boolean;
  setDrawerOpen: (open: boolean) => void;

  isSearchOpen: boolean;
  setSearchOpen: (open: boolean) => void;

  completedSessionIDs: Set<string>;
  addCompletedSession: (id: string) => void;
  clearCompletedSession: (id: string) => void;
  clearAllCompletedSessions: () => void;

  isNotificationsEnabled: boolean;
  setNotificationsEnabled: (enabled: boolean) => void;
  /** Off because the browser no longer allows notifications, not a choice. */
  forgetNotificationsEnabled: () => void;

  isNotificationBannerDismissed: boolean;
  dismissNotificationBanner: () => void;

  isSoundEnabled: boolean;
  toggleSound: () => void;

  // Artifact panel
  artifactTenantScope: ArtifactTenantScope | null;
  setArtifactTenantScope: (scope: ArtifactTenantScope | null) => void;
  artifactPanel: ArtifactPanelState;
  // `persist: false` skips the localStorage write — used by the public
  // /tour demo so a scripted open/close never leaks into the panel state
  // the real copilot restores on load.
  openArtifact: (ref: ArtifactRef, opts?: { persist?: boolean }) => void;
  closeArtifactPanel: (opts?: { persist?: boolean }) => void;
  clearArtifactPreview: () => void;
  resetArtifactPanel: () => void;
  goBackArtifact: () => void;
  /** Otto overwrote `replacedFileId`, whose id is now dead: every ref the panel
   *  holds to it becomes `next`. Opens nothing and adds no history. */
  followArtifactOverwrite: (replacedFileId: string, next: ArtifactRef) => void;
  toggleContextPanel: () => void;
  /** Opens the panel on `tab`, or closes it if that tab is already showing. */
  toggleContextPanelTab: (tab: ContextPanelTab) => void;
  contextPanelExpert: ContextPanelExpert | null;
  setContextPanelExpert: (expert: ContextPanelExpert | null) => void;
  /** The integrations tab for `expert`, toggled like any other tab. */
  toggleIntegrationsPanel: (expert: ContextPanelExpert) => void;
  /** Forget the remembered preview — called on session entry so a new chat
   *  can never restore the previous chat's artifact. */
  clearLastArtifact: () => void;
  /** Remember the chat's desktop stream and show it if nothing else is open.
   *  `show: false` only remembers it (mobile has no computer face to open). */
  registerComputerStream: (
    ref: DesktopStreamRef,
    opts?: { show?: boolean },
  ) => void;
  /** Open the side panel on its computer face. */
  openComputer: () => void;
  /** Leave the computer face for whatever was under it: the preview, the
   *  tab, or a closed panel. Remembered previews survive either way. */
  closeComputer: () => void;
  setArtifactPanelMode: (mode: ArtifactPanelMode) => void;
  openContextPanelForFiles: () => void;
  showFilesTab: () => void;

  // Card-based auto-open: ArtifactCard registers itself on mount, the store
  // decides whether to auto-open. Much simpler than message-scanning.
  registerArtifactForAutoOpen: (ref: ArtifactRef) => void;
  setAutoOpenReady: () => void;
  markUserClosedForAutoOpen: () => void;
  resetAutoOpenState: () => void;

  /** Model tier: 'standard' (default) or 'advanced' (highest-capability). */
  copilotLlmModel: CopilotLlmModel;
  setCopilotLlmModel: (model: CopilotLlmModel) => void;

  /**
   * Authentication route locked into the next session when it is created.
   * `null` until something chooses — the user via the picker, or the default
   * they set in Settings, which the server marks on the transport list.
   */
  copilotLlmAuth: CopilotLlmAuthSelection | null;
  setCopilotLlmAuth: (selection: CopilotLlmAuthSelection) => void;

  /** Developer dry-run mode: sessions created with dry_run=true. */
  isDryRun: boolean;
  setIsDryRun: (enabled: boolean) => void;

  /** The chat begun last in this tab. Here, as the chat's host is mounted anew
   *  once its chat has an id. */
  chatBegunHere: string | null;
  setChatBegunHere: (sessionId: string) => void;

  /** The open chat, once it is known to be no run of a routine. What stands
   *  beside the chat's host asks (`useMayBeRoutineRun`). */
  chatThatIsNoRun: string | null;
  setChatThatIsNoRun: (sessionId: string | null) => void;

  newChatExecutionTarget: NewChatExecutionTarget;
  setNewChatExecutionTarget: (target: NewChatExecutionTarget) => void;
  resetNewChatExecutionTarget: () => void;
  isExecutionTargetPickerOpen: boolean;
  setExecutionTargetPickerOpen: (open: boolean) => void;
  executionTargetError: string | null;
  setExecutionTargetError: (error: string | null) => void;

  clearCopilotLocalData: () => void;
}

// ── Card-based auto-open tracking ───────────────────────────────────
// Module-level state — not in Zustand to avoid unnecessary re-renders.
// ArtifactCard calls registerArtifactForAutoOpen on mount; the store
// decides whether to auto-open based on these flags.
const _autoOpenKnownIds = new Set<string>();
let _autoOpenReady = false;
let _autoOpenUserClosed = false;
// Whether the computer face was opened over a closed panel, so leaving it
// closes the panel again instead of revealing a tab nobody had open.
let _computerOverClosedPanel = false;

function sameArtifactScope(a: ArtifactRef, b: ArtifactRef) {
  return a.organizationId === b.organizationId && a.teamId === b.teamId;
}

function withArtifactScope(
  ref: ArtifactRef,
  scope: ArtifactTenantScope | null,
): ArtifactRef {
  if ("organizationId" in ref || "teamId" in ref || scope === null) return ref;
  return {
    ...ref,
    organizationId: scope.organizationId,
    teamId: scope.teamId,
  };
}

export const useCopilotUIStore = create<CopilotUIState>((set, get) => ({
  initialPrompt: null,
  setInitialPrompt: (prompt) => set({ initialPrompt: prompt }),

  recoveredDraft: null,
  restoreDraft: (text) =>
    set((state) => ({
      recoveredDraft: state.recoveredDraft
        ? `${state.recoveredDraft}\n\n${text}`
        : text,
    })),
  clearRecoveredDraft: () => set({ recoveredDraft: null }),

  refusedMessages: {},
  giveBackRefused: (sessionId, message) =>
    set(({ refusedMessages }) => ({
      refusedMessages: {
        ...refusedMessages,
        [sessionId]: [...(refusedMessages[sessionId] ?? []), message],
      },
    })),
  takeRefused: (sessionId, count) =>
    set(({ refusedMessages }) => {
      const { [sessionId]: waiting = [], ...others } = refusedMessages;
      const rest = waiting.slice(count);
      return {
        refusedMessages: rest.length
          ? { ...others, [sessionId]: rest }
          : others,
      };
    }),

  givenBack: null,
  noteGivenBack: (givenBack) => set({ givenBack }),

  sentMessageCount: 0,
  notifyMessageSent: () =>
    set((state) => ({ sentMessageCount: state.sentMessageCount + 1 })),

  chatBegunHere: null,
  setChatBegunHere: (sessionId) => set({ chatBegunHere: sessionId }),

  chatThatIsNoRun: null,
  setChatThatIsNoRun: (sessionId) => set({ chatThatIsNoRun: sessionId }),

  adoptedExpertThreads: new Set<string>(),
  markExpertThreadAdopted: (expertId) =>
    set((state) => {
      const next = new Set(state.adoptedExpertThreads);
      next.add(expertId);
      return { adoptedExpertThreads: next };
    }),

  contextPanelWidth: getPersistedContextWidth(),
  artifactPanelWidth: getPersistedArtifactWidth(),
  setContextPanelWidth: (width) => {
    scheduleWidthPersist(Key.COPILOT_CONTEXT_PANEL_WIDTH, width);
    set({ contextPanelWidth: width });
  },
  setArtifactPanelWidth: (width) => {
    scheduleWidthPersist(Key.COPILOT_ARTIFACT_PANEL_WIDTH, width);
    set({ artifactPanelWidth: width });
  },

  sessionToDelete: null,
  setSessionToDelete: (target) => set({ sessionToDelete: target }),

  isDrawerOpen: false,
  setDrawerOpen: (open) => set({ isDrawerOpen: open }),

  isSearchOpen: false,
  setSearchOpen: (open) => set({ isSearchOpen: open }),

  completedSessionIDs: isClient
    ? parseSessionIDs(storage.get(Key.COPILOT_COMPLETED_SESSIONS))
    : new Set(),
  addCompletedSession: (id) =>
    set((state) => {
      const next = new Set(state.completedSessionIDs);
      next.add(id);
      persistCompletedSessions(next);
      return { completedSessionIDs: next };
    }),
  clearCompletedSession: (id) =>
    set((state) => {
      const next = new Set(state.completedSessionIDs);
      next.delete(id);
      persistCompletedSessions(next);
      return { completedSessionIDs: next };
    }),
  clearAllCompletedSessions: () => {
    persistCompletedSessions(new Set());
    set({ completedSessionIDs: new Set<string>() });
  },

  isNotificationsEnabled: getPersistedNotificationsEnabled(),
  setNotificationsEnabled: (enabled) => {
    // An "off" stored before the banner existed is its only record of being
    // dismissed; keep that record once the stored "false" is replaced.
    if (enabled && getPersistedNotificationBannerDismissed()) {
      storage.set(Key.COPILOT_NOTIFICATION_BANNER_DISMISSED, "true");
    }
    storage.set(Key.COPILOT_NOTIFICATIONS_ENABLED, String(enabled));
    set({ isNotificationsEnabled: enabled });
  },
  forgetNotificationsEnabled: () => {
    storage.clean(Key.COPILOT_NOTIFICATIONS_ENABLED);
    set({ isNotificationsEnabled: false });
  },

  isNotificationBannerDismissed: getPersistedNotificationBannerDismissed(),
  dismissNotificationBanner: () => {
    storage.set(Key.COPILOT_NOTIFICATION_BANNER_DISMISSED, "true");
    set({ isNotificationBannerDismissed: true });
  },

  isSoundEnabled:
    !isClient || storage.get(Key.COPILOT_SOUND_ENABLED) !== "false",
  toggleSound: () =>
    set((state) => {
      const next = !state.isSoundEnabled;
      storage.set(Key.COPILOT_SOUND_ENABLED, String(next));
      return { isSoundEnabled: next };
    }),

  // Artifact panel
  artifactTenantScope: null,
  setArtifactTenantScope: (scope) =>
    set((state) => {
      if (
        state.artifactTenantScope?.organizationId === scope?.organizationId &&
        state.artifactTenantScope?.teamId === scope?.teamId
      ) {
        return state;
      }
      return {
        artifactTenantScope: scope,
        artifactPanel: {
          ...state.artifactPanel,
          activeArtifact: null,
          history: [],
          lastArtifact: null,
        },
      };
    }),
  artifactPanel: {
    isOpen: getPersistedOpen(),
    activeArtifact: null,
    history: [],
    activeTab: getPersistedTab(),
    lastArtifact: null,
    mode: "artifact",
    computer: null,
    isComputerOpen: false,
  },
  openArtifact: (ref, opts) =>
    set((state) => {
      const scopedRef = withArtifactScope(ref, state.artifactTenantScope);
      const { activeArtifact, history: prevHistory } = state.artifactPanel;
      const topOfHistory = prevHistory[prevHistory.length - 1];
      const isReturningToTop =
        topOfHistory?.id === scopedRef.id &&
        sameArtifactScope(topOfHistory, scopedRef);
      const shouldPushHistory =
        activeArtifact != null &&
        (activeArtifact.id !== scopedRef.id ||
          !sameArtifactScope(activeArtifact, scopedRef));
      const MAX_HISTORY = 25;
      const history = isReturningToTop
        ? prevHistory.slice(0, -1)
        : shouldPushHistory
          ? [...prevHistory, activeArtifact!].slice(-MAX_HISTORY)
          : prevHistory;
      if (isClient && opts?.persist !== false)
        storage.set(Key.COPILOT_CONTEXT_PANEL_OPEN, "true");
      // A card for the version already open must not make it a new document.
      const documentId =
        activeArtifact?.id === scopedRef.id &&
        sameArtifactScope(activeArtifact, scopedRef)
          ? activeArtifact.documentId
          : undefined;
      return {
        artifactPanel: {
          ...state.artifactPanel,
          isOpen: true,
          activeArtifact: documentId
            ? { ...scopedRef, documentId, sourceUrl: activeArtifact!.sourceUrl }
            : scopedRef,
          history,
          mode: "artifact",
          // A document opened over the computer face takes the panel; the
          // flag must follow, or the controls read the computer as showing.
          isComputerOpen: false,
        },
      };
    }),
  closeArtifactPanel: (opts) =>
    set((state) => {
      if (isClient && opts?.persist !== false)
        storage.set(Key.COPILOT_CONTEXT_PANEL_OPEN, "false");
      // NOTE: deliberately does NOT set _autoOpenUserClosed. Unlike
      // toggleContextPanel (a user action), closeArtifactPanel is also the
      // programmatic collapse path — useCollapseContextPanelOnSession calls it
      // on every session entry, right before the auto-open hooks reopen the
      // panel. Suppressing auto-open here would break that collapse→reopen
      // flow. Unwanted reopen-after-user-close is already prevented per-session
      // by the auto-open hooks' own "triggered" guards.
      return {
        // Clear the preview too: the drawer is gated solely on activeArtifact,
        // so leaving it set would float a drawer with no panel behind it (and
        // a later openArtifact would wrongly treat the closed artifact as
        // back-stack history).
        artifactPanel: {
          ...state.artifactPanel,
          isOpen: false,
          activeArtifact: null,
          history: [],
          // Remember what was previewing so the sidebar toggle can bring it
          // back; closing from the tabs view remembers nothing.
          lastArtifact: state.artifactPanel.activeArtifact,
          isComputerOpen: false,
        },
      };
    }),
  clearArtifactPreview: () =>
    set((state) => ({
      artifactPanel: {
        ...state.artifactPanel,
        activeArtifact: null,
        history: [],
        isComputerOpen: false,
      },
    })),
  resetArtifactPanel: () =>
    set((state) => ({
      artifactPanel: {
        ...state.artifactPanel,
        activeArtifact: null,
        history: [],
        lastArtifact: null,
        mode: "artifact",
        computer: null,
        isComputerOpen: false,
      },
    })),
  registerComputerStream: (ref, opts) =>
    set((state) => {
      const { activeArtifact, isComputerOpen, isOpen, computer } =
        state.artifactPanel;
      // A desktop the model just started is the thing to look at: show it
      // unless an artifact preview is already holding the panel. A desktop
      // already registered is not news: its card remounts whenever the
      // streaming chain collapses and re-expands its rows, and that must not
      // reopen a computer the user has hidden.
      const isNews = computer?.sandbox_id !== ref.sandbox_id;
      const showNow =
        opts?.show !== false &&
        (isComputerOpen || (isNews && activeArtifact == null));
      if (showNow && !isComputerOpen) _computerOverClosedPanel = !isOpen;
      return {
        artifactPanel: {
          ...state.artifactPanel,
          computer: ref,
          // Selecting the face is not enough if the panel itself is closed.
          isOpen: showNow ? true : state.artifactPanel.isOpen,
          isComputerOpen: showNow || isComputerOpen,
          mode: showNow ? "computer" : state.artifactPanel.mode,
        },
      };
    }),
  openComputer: () =>
    set((state) => {
      if (!state.artifactPanel.isComputerOpen)
        _computerOverClosedPanel = !state.artifactPanel.isOpen;
      return {
        artifactPanel: {
          ...state.artifactPanel,
          isOpen: true,
          mode: "computer",
          isComputerOpen: true,
        },
      };
    }),
  closeComputer: () =>
    set((state) => {
      const { activeArtifact } = state.artifactPanel;
      // Under a preview or an open tab the document face is already there;
      // over a panel that was closed, close it again. Neither path touches
      // lastArtifact, unlike closeArtifactPanel.
      const closeAgain = activeArtifact == null && _computerOverClosedPanel;
      _computerOverClosedPanel = false;
      if (closeAgain && isClient)
        storage.set(Key.COPILOT_CONTEXT_PANEL_OPEN, "false");
      return {
        artifactPanel: {
          ...state.artifactPanel,
          isOpen: closeAgain ? false : state.artifactPanel.isOpen,
          mode: "artifact",
          isComputerOpen: false,
        },
      };
    }),
  setArtifactPanelMode: (mode) =>
    set((state) => {
      // openComputer persists nothing (a reload cannot restore the computer
      // face), so a panel it opened is still stored as closed. Turned to its
      // document face it is an ordinary open panel and must survive a reload.
      if (isClient && mode === "artifact" && state.artifactPanel.isOpen)
        storage.set(Key.COPILOT_CONTEXT_PANEL_OPEN, "true");
      return {
        artifactPanel: {
          ...state.artifactPanel,
          mode,
          // Switching to the artifact face closes the computer face, so a
          // later registerComputerStream does not flip the panel back.
          isComputerOpen: mode === "computer",
        },
      };
    }),
  goBackArtifact: () =>
    set((state) => {
      const { history } = state.artifactPanel;
      if (history.length === 0) return state;
      const previous = history[history.length - 1];
      return {
        artifactPanel: {
          ...state.artifactPanel,
          activeArtifact: previous,
          history: history.slice(0, -1),
        },
      };
    }),
  followArtifactOverwrite: (replacedFileId, next) => {
    const { activeArtifact, history } = get().artifactPanel;
    const matches = (ref: ArtifactRef) =>
      ref.id === replacedFileId && sameArtifactScope(ref, next);
    if (!(activeArtifact && matches(activeArtifact)) && !history.some(matches))
      return;
    forgetArtifactContent({ ...next, id: replacedFileId });
    const follow = (ref: ArtifactRef) =>
      matches(ref) ? { ...next, documentId: ref.documentId ?? ref.id } : ref;
    const followedActive = activeArtifact && follow(activeArtifact);
    set((state) => ({
      artifactPanel: {
        ...state.artifactPanel,
        activeArtifact: followedActive,
        // An old card clicked mid-turn pushes the new version onto the back
        // stack; following would then leave Back going nowhere.
        history: history
          .map(follow)
          .filter((ref) => ref.id !== followedActive?.id),
      },
    }));
  },
  toggleContextPanel: () =>
    set((state) => {
      const nextOpen = !state.artifactPanel.isOpen;
      if (isClient)
        storage.set(Key.COPILOT_CONTEXT_PANEL_OPEN, String(nextOpen));
      // Persist the new open state. Either direction clears any open preview:
      // opening lands on the tabs view, and closing must also drop
      // activeArtifact so the artifact drawer (gated solely on activeArtifact)
      // can't stay floating after its parent panel is hidden. Closing also
      // counts as an explicit close for files auto-open.
      if (!nextOpen) _autoOpenUserClosed = true;
      return {
        artifactPanel: {
          ...state.artifactPanel,
          isOpen: nextOpen,
          activeArtifact: null,
          history: [],
          isComputerOpen: false,
        },
      };
    }),
  clearLastArtifact: () =>
    set((state) => ({
      artifactPanel: {
        ...state.artifactPanel,
        activeTab:
          state.artifactPanel.activeTab === "integrations"
            ? "files"
            : state.artifactPanel.activeTab,
        lastArtifact: null,
        // A new chat has its own computer; never show the previous chat's.
        computer: null,
        isComputerOpen: false,
        mode: "artifact",
      },
    })),
  toggleContextPanelTab: (tab) =>
    set((state) => {
      const { isOpen, activeTab, activeArtifact, isComputerOpen } =
        state.artifactPanel;
      // An open preview or the computer face covers the panel, so a click
      // there means "show me the tab again" rather than "close" — only a
      // visible matching tab closes.
      const nextOpen = !(
        isOpen &&
        activeTab === tab &&
        activeArtifact == null &&
        !isComputerOpen
      );
      if (isClient) {
        storage.set(Key.COPILOT_CONTEXT_PANEL_OPEN, String(nextOpen));
        storage.set(Key.COPILOT_CONTEXT_PANEL_TAB, tab);
      }
      if (!nextOpen) _autoOpenUserClosed = true;
      return {
        artifactPanel: {
          ...state.artifactPanel,
          isOpen: nextOpen,
          activeTab: tab,
          activeArtifact: null,
          history: [],
          // Closing from the tab view forgets the remembered preview, so the
          // next sidebar click reopens the tab rather than an older artifact.
          lastArtifact: nextOpen ? state.artifactPanel.lastArtifact : null,
          // The tab takes the panel from the computer face.
          mode: "artifact",
          isComputerOpen: false,
        },
      };
    }),
  contextPanelExpert: null,
  setContextPanelExpert: (expert) => set({ contextPanelExpert: expert }),
  toggleIntegrationsPanel: (expert) => {
    set({ contextPanelExpert: expert });
    get().toggleContextPanelTab("integrations");
  },
  openContextPanelForFiles: () => {
    if (_autoOpenUserClosed) return;
    if (isClient) {
      storage.set(Key.COPILOT_CONTEXT_PANEL_OPEN, "true");
      storage.set(Key.COPILOT_CONTEXT_PANEL_TAB, "files");
    }
    set((state) => ({
      artifactPanel: {
        ...state.artifactPanel,
        isOpen: true,
        activeTab: "files",
        activeArtifact: null,
        history: [],
        mode: "artifact",
        isComputerOpen: false,
      },
    }));
  },

  // Explicit user action (the artifact panel's files button): drops the open
  // preview or the computer face and docks the files tab.
  showFilesTab: () => {
    if (isClient) {
      storage.set(Key.COPILOT_CONTEXT_PANEL_OPEN, "true");
      storage.set(Key.COPILOT_CONTEXT_PANEL_TAB, "files");
    }
    set((state) => ({
      artifactPanel: {
        ...state.artifactPanel,
        isOpen: true,
        activeTab: "files",
        activeArtifact: null,
        history: [],
        mode: "artifact",
        isComputerOpen: false,
      },
    }));
  },

  // ── Card-based auto-open actions ─────────────────────────────────
  registerArtifactForAutoOpen: (ref) => {
    // Auto-open is disabled — the drawer only opens on explicit click.
    // We still track the ID so we can upgrade activeArtifact metadata when
    // a richer ref (e.g. file-part with real MIME) arrives for the same id.
    if (_autoOpenKnownIds.has(ref.id)) {
      const active = get().artifactPanel.activeArtifact;
      if (active?.id === ref.id && !active.mimeType && ref.mimeType) {
        set((state) => ({
          artifactPanel: {
            ...state.artifactPanel,
            activeArtifact: withArtifactScope(ref, state.artifactTenantScope),
          },
        }));
      }
      return;
    }
    _autoOpenKnownIds.add(ref.id);
  },
  setAutoOpenReady: () => {
    _autoOpenReady = true;
  },
  markUserClosedForAutoOpen: () => {
    _autoOpenUserClosed = true;
  },
  resetAutoOpenState: () => {
    _autoOpenKnownIds.clear();
    _autoOpenReady = false;
    _autoOpenUserClosed = false;
  },

  copilotLlmModel: (() => {
    const saved = isClient ? storage.get(Key.COPILOT_MODEL) : null;
    return saved === "advanced" ? "advanced" : "standard";
  })(),
  setCopilotLlmModel: (model) => {
    storage.set(Key.COPILOT_MODEL, model);
    set({ copilotLlmModel: model });
  },

  copilotLlmAuth: null,
  setCopilotLlmAuth: (selection) => {
    set({ copilotLlmAuth: selection });
  },

  isDryRun: isClient && storage.get(Key.COPILOT_DRY_RUN) === "true",
  setIsDryRun: (enabled) => {
    if (enabled) {
      storage.set(Key.COPILOT_DRY_RUN, "true");
    } else {
      storage.clean(Key.COPILOT_DRY_RUN);
    }
    set({ isDryRun: enabled });
  },

  newChatExecutionTarget: { kind: "cloud" },
  setNewChatExecutionTarget: (target) =>
    set({ newChatExecutionTarget: target }),
  resetNewChatExecutionTarget: () =>
    set({
      newChatExecutionTarget: { kind: "cloud" },
      isExecutionTargetPickerOpen: false,
      executionTargetError: null,
    }),
  isExecutionTargetPickerOpen: false,
  setExecutionTargetPickerOpen: (open) =>
    set({ isExecutionTargetPickerOpen: open }),
  executionTargetError: null,
  setExecutionTargetError: (error) => set({ executionTargetError: error }),

  clearCopilotLocalData: () => {
    clearContentCache();
    _autoOpenKnownIds.clear();
    _autoOpenReady = false;
    _autoOpenUserClosed = false;
    storage.clean(Key.COPILOT_NOTIFICATIONS_ENABLED);
    storage.clean(Key.COPILOT_SOUND_ENABLED);
    storage.clean(Key.COPILOT_NOTIFICATION_BANNER_DISMISSED);
    storage.clean(Key.COPILOT_NOTIFICATION_DIALOG_DISMISSED);
    storage.clean(Key.COPILOT_CONTEXT_PANEL_OPEN);
    storage.clean(Key.COPILOT_CONTEXT_PANEL_TAB);
    storage.clean(Key.COPILOT_CONTEXT_PANEL_WIDTH);
    storage.clean(Key.COPILOT_ARTIFACT_PANEL_WIDTH);
    storage.clean(Key.COPILOT_COMPLETED_SESSIONS);
    storage.clean(Key.COPILOT_DRY_RUN);
    // Retired key — still cleaned so a user who set it before the control
    // was removed does not keep a dead entry forever.
    storage.clean(Key.COPILOT_MODE);
    storage.clean(Key.COPILOT_MODEL);
    storage.clean(Key.COPILOT_LOCAL_PC_WARNING_ACKED);
    set({
      completedSessionIDs: new Set<string>(),
      contextPanelWidth: DEFAULT_PANEL_WIDTH,
      artifactPanelWidth: DEFAULT_ARTIFACT_PANEL_WIDTH,
      isSearchOpen: false,
      isNotificationsEnabled: false,
      isNotificationBannerDismissed: false,
      isSoundEnabled: true,
      contextPanelExpert: null,
      artifactPanel: {
        isOpen: false,
        activeArtifact: null,
        history: [],
        activeTab: "files",
        lastArtifact: null,
        mode: "artifact",
        computer: null,
        isComputerOpen: false,
      },
      copilotLlmModel: "standard",
      copilotLlmAuth: null,
      isDryRun: false,
      newChatExecutionTarget: { kind: "cloud" },
      isExecutionTargetPickerOpen: false,
      executionTargetError: null,
    });
  },
}));
