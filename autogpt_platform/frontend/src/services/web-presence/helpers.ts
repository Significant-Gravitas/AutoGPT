import { postPushReportWhetherAWebTabIsInUse } from "@/app/api/__generated__/endpoints/push/push";

// The backend forgets a tab that has not reported for 150 seconds.
const REPORT_INTERVAL_MS = 60_000;
// A shown, focused tab nobody has touched for this long counts as left.
const IDLE_AFTER_MS = 3 * 60_000;

const INPUT_EVENTS = ["pointerdown", "keydown", "wheel", "touchstart"] as const;
const CHANGE_EVENTS = ["focus", "blur"] as const;

/**
 * Tells the backend whether the person is using this tab, so a reply they
 * can see here does not also ring their phone. Returns a function that stops
 * the reports and says the tab is no longer in use.
 */
export function startPresenceReports() {
  const tabID = crypto.randomUUID();
  let lastInputAt = Date.now();
  let reportedInUse = false;
  // An "in use" report still on its way, which could land after a later
  // "left" and undo it.
  let pendingInUse: Promise<void> | null = null;

  function isInUse() {
    return (
      document.visibilityState === "visible" &&
      document.hasFocus() &&
      Date.now() - lastInputAt < IDLE_AFTER_MS
    );
  }

  function send(active: boolean) {
    reportedInUse = active;
    const request = postPushReportWhetherAWebTabIsInUse(
      { tab_id: tabID, active },
      { keepalive: true },
    ).then(
      () => undefined,
      () => {
        // A lost "in use" report only means the phone rings as it would
        // without one. A lost "left" report would keep the phone quiet until
        // the backend forgets the tab, so the next report says it again.
        if (!active) reportedInUse = true;
      },
    );
    if (active) {
      pendingInUse = request;
      request.then(() => {
        if (pendingInUse === request) pendingInUse = null;
      });
      return;
    }
    // "Left" goes out at once, so a closing page still sends it. If an "in
    // use" report was still on its way, say "left" again once it has landed.
    pendingInUse?.then(() => {
      if (!reportedInUse) send(false);
    });
  }

  function report() {
    const inUse = isInUse();
    if (!inUse && !reportedInUse) return;
    send(inUse);
  }

  function handleInput() {
    lastInputAt = Date.now();
    if (!reportedInUse) report();
  }

  function handleLeave() {
    if (reportedInUse) send(false);
  }

  report();
  const timer = window.setInterval(report, REPORT_INTERVAL_MS);
  for (const name of INPUT_EVENTS) {
    window.addEventListener(name, handleInput, { passive: true });
  }
  for (const name of CHANGE_EVENTS) window.addEventListener(name, report);
  document.addEventListener("visibilitychange", report);
  window.addEventListener("pagehide", handleLeave);

  return function stop() {
    window.clearInterval(timer);
    for (const name of INPUT_EVENTS) {
      window.removeEventListener(name, handleInput);
    }
    for (const name of CHANGE_EVENTS) window.removeEventListener(name, report);
    document.removeEventListener("visibilitychange", report);
    window.removeEventListener("pagehide", handleLeave);
    handleLeave();
  };
}
