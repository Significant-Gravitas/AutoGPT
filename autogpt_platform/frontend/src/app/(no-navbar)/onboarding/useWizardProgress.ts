import {
  getV1OnboardingState,
  patchV1UpdateOnboardingState,
} from "@/app/api/__generated__/endpoints/onboarding/onboarding";
import type { UserOnboarding } from "@/app/api/__generated__/models/userOnboarding";
import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { v4 as uuidv4 } from "uuid";
import {
  clearLocalProgress,
  readProgress,
  resumeStep,
  sameProgress,
} from "./progress";
import { loadWizardProgress } from "./loadWizardProgress";
import { clearSkippedRecordings } from "./steps/BrainDumpStep/recordingStore";
import { createProgressSaver } from "./progress-saver";
import {
  snapshotProgress,
  type StepLayout,
  useOnboardingWizardStore,
} from "./store";

export function useWizardProgress({
  userID,
  ready,
  steps,
  hasPaywall = true,
  isUserSettled = true,
  serverRead = null,
}: {
  userID: string | null;
  ready: boolean;
  isUserSettled?: boolean;
  steps: StepLayout;
  hasPaywall?: boolean;
  /** The onboarding state the server read for this page's first render. */
  serverRead?: { userID: string; state: UserOnboarding } | null;
}) {
  const router = useRouter();
  const params = useSearchParams();
  const currentUserID = useRef(userID);
  currentUserID.current = userID;
  const latest = useRef({ steps, params, router, hasPaywall });
  latest.current = { steps, params, router, hasPaywall };
  const layout = JSON.stringify(steps);
  const reloadLatest = useRef(false);
  const accountChanged = useRef(false);
  const [attempt, setAttempt] = useState(0);
  const [status, setStatus] = useState({
    userID,
    layout: "",
    loaded: false,
    loadError: false,
    conflict: false,
    error: null as string | null,
  });
  const saver = useRef<ReturnType<typeof createProgressSaver> | null>(null);
  const early = useRef<EarlyLoad | null>(null);
  // Names and numbers this page's saves, so a save it stopped waiting for
  // that lands later can't get its next save refused (#17158).
  const writer = useRef<{ id: string; seq: number } | null>(null);
  // The server's read stands in for the first load only: a retry, or a
  // reload after the account changed, asks the server again.
  const pendingServerRead = useRef(serverRead);

  // The read only needs the account, so it runs while the layout's own reads
  // are in flight; the effect below applies it once the layout is ready.
  useEffect(() => {
    if (!userID || !isUserSettled) return;
    const abort = new AbortController();
    const serverState =
      attempt === 0 && pendingServerRead.current?.userID === userID
        ? pendingServerRead.current.state
        : undefined;
    pendingServerRead.current = null;
    const load: EarlyLoad = {
      userID,
      attempt,
      abort,
      result: loadWizardProgress(
        userID,
        reloadLatest.current,
        abort,
        serverState,
      ),
    };
    early.current = load;
    return () => {
      // Once applied, the read belongs to the effect below, which cancels it.
      if (early.current !== load) return;
      early.current = null;
      abort.abort();
    };
  }, [userID, isUserSettled, attempt]);

  useEffect(() => {
    if (!ready || !userID) return;
    let active = true;
    let unsubscribe: (() => void) | undefined;
    const pending =
      early.current?.userID === userID && early.current.attempt === attempt
        ? early.current
        : null;
    early.current = null;
    const abort = pending?.abort ?? new AbortController();
    const { steps, params, router } = latest.current;
    // uuidv4({}) rather than crypto.randomUUID, which is missing on plain HTTP.
    writer.current ??= { id: uuidv4({}), seq: 0 };
    const tab = writer.current;
    const isCurrent = () => active && currentUserID.current === userID;
    useOnboardingWizardStore.getState().reset();
    setStatus({
      userID,
      layout,
      loaded: false,
      loadError: false,
      conflict: false,
      error: null,
    });

    function conflict() {
      if (isCurrent())
        setStatus({
          userID,
          layout,
          loaded: false,
          loadError: true,
          conflict: true,
          error:
            "Onboarding was updated in another session. Reload its latest progress to continue. This device's unsaved answers will be replaced.",
        });
    }

    async function initialize() {
      const result = await (pending?.result ??
        loadWizardProgress(userID!, reloadLatest.current, abort));
      if (!isCurrent()) return;
      if (result.kind === "complete") {
        clearLocalProgress(userID!);
        void clearSkippedRecordings(userID!).catch(() => undefined);
        router.replace("/home");
        return;
      }
      if (result.kind === "conflict") {
        conflict();
        return;
      }
      if (result.kind !== "ready") {
        accountChanged.current = result.kind === "accountChanged";
        setStatus({
          userID,
          layout,
          loaded: false,
          loadError: true,
          conflict: false,
          error: accountChanged.current
            ? "Your signed-in account changed. Reload the page to restore its progress."
            : "We couldn't restore your onboarding progress. Please retry.",
        });
        return;
      }
      const { progress, revision, offline, needsSync } = result;
      if (!offline) reloadLatest.current = false;
      const controller = createProgressSaver({
        userID: userID!,
        initialRevision: revision,
        onConflict: conflict,
        async save(wizardProgress, wizardRevision, signal) {
          if (!isCurrent()) throw new Error("Your account changed.");
          tab.seq += 1;
          const result = await patchV1UpdateOnboardingState(
            {
              wizardProgress,
              wizardRevision,
              wizardUserId: userID!,
              wizardWriterId: tab.id,
              wizardWriteSeq: tab.seq,
            },
            { signal },
          );
          if (result.status !== 200) {
            throw Object.assign(new Error("Could not save onboarding."), {
              status: result.status,
            });
          }
          if (result.data.userId !== userID) {
            accountChanged.current = true;
            throw Object.assign(new Error("Your signed-in account changed."), {
              status: 409,
            });
          }
          return result.data.wizardRevision ?? wizardRevision + 1;
        },
        async load(signal) {
          if (!isCurrent()) throw new Error("Your account changed.");
          const result = await getV1OnboardingState({ signal });
          if (result.status !== 200)
            throw new Error("Could not load onboarding.");
          if (result.data.userId !== userID) {
            accountChanged.current = true;
            return null;
          }
          return {
            progress: readProgress(result.data.wizardProgress),
            revision: result.data.wizardRevision ?? 0,
          };
        },
        onError(error) {
          if (isCurrent()) setStatus((state) => ({ ...state, error }));
        },
      });
      saver.current = controller;
      const currentStep = resumeStep({
        progress,
        steps,
        requestedStep: params.get("step"),
        hasPaywall: latest.current.hasPaywall,
      });
      const { currentStep: savedStep, version, ...fields } = progress ?? {};
      void savedStep;
      void version;
      useOnboardingWizardStore.setState({
        ...fields,
        userID,
        steps,
        currentStep,
        flushProgress: controller.flush,
      });
      setStatus({
        userID,
        layout,
        loaded: true,
        loadError: false,
        conflict: false,
        error: offline
          ? "Your saved progress is available on this device. Changes will sync when the connection returns."
          : null,
      });
      // The step shown is the step saved: the server records which reply
      // step a person was shown from it, and resuming maps the brain dump
      // and the interview onto whichever of the two a layout holds.
      let previous = snapshotProgress();
      if (needsSync || (progress && !sameProgress(previous, progress)))
        controller.enqueue(previous);
      unsubscribe = useOnboardingWizardStore.subscribe((state) => {
        if (!isCurrent() || state.userID !== userID) return;
        const snapshot = snapshotProgress();
        if (sameProgress(snapshot, previous)) return;
        previous = snapshot;
        controller.enqueue(snapshot);
      });
    }
    void initialize();
    return () => {
      active = false;
      abort.abort();
      unsubscribe?.();
      saver.current?.dispose();
      saver.current = null;
      if (currentUserID.current !== userID)
        useOnboardingWizardStore.getState().reset();
    };
  }, [userID, ready, layout, attempt]);

  function retry() {
    if (accountChanged.current) {
      window.location.reload();
      return;
    }
    if (status.loadError) {
      reloadLatest.current = status.conflict;
      setAttempt((value) => value + 1);
    } else void saver.current?.flush().catch(() => undefined);
  }

  function finish() {
    saver.current?.dispose();
    if (!userID) return;
    clearLocalProgress(userID);
    void clearSkippedRecordings(userID).catch(() => undefined);
  }

  return {
    isReady:
      status.loaded && status.userID === userID && status.layout === layout,
    error: status.userID === userID ? status.error : null,
    conflict: status.userID === userID && status.conflict,
    retry,
    finish,
  };
}

interface EarlyLoad {
  userID: string;
  attempt: number;
  abort: AbortController;
  result: ReturnType<typeof loadWizardProgress>;
}
