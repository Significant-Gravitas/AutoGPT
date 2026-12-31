import { isKey } from "@/lib/keyboard";

import { stopWithNextOpen, stopWithPendingOpen } from "./pending-open";
import { useOrgTeamStore } from "./store";

const CHECK_MS = 100;
const HOME_MAX_WAIT_MS = 30_000;

interface Args {
  // The switch is still the last thing the person asked for.
  isWanted: () => boolean;
  goHome: () => void;
}

/**
 * Any write to the URL cancels a navigation still on its way, whoever makes
 * it, and the page a switch leaves can still make one (a filter kept in the
 * address, a checkout's return). When that happens before Home has opened,
 * this goes there again, once. Not once the person has done something
 * themselves: they may have gone elsewhere, and that navigation isn't
 * visible here until it lands.
 */
export function insistOnHome({ isWanted, goHome }: Args) {
  const { leavingPath } = useOrgTeamStore.getState();
  if (leavingPath === null) return;

  // Every write replaces this object, one that leaves the URL as it was too.
  const { state } = window.history;
  const stop = checkUntilTheyAct(() => {
    const isLeaving =
      useOrgTeamStore.getState().leavingPath === leavingPath &&
      window.location.pathname === leavingPath;
    if (!isLeaving || !isWanted()) return stop();
    if (window.history.state === state) return;
    stop();
    goHome();
  });
  stopWithPendingOpen(stop);
}

interface LostArgs {
  // The same person is still signed in.
  isWanted: () => boolean;
  homePath: string;
  goHome: () => void;
}

/**
 * For somebody who lost the organization they had open. A link they had
 * already pressed can still open its page in place of Home, and that page can
 * write to the URL in turn: this goes Home again after each, until it is
 * there, another organization is opened, or the person does something
 * themselves. Answers how to stop it.
 */
export function insistOnHomeAfterLoss({
  isWanted,
  homePath,
  goHome,
}: LostArgs) {
  let { state } = window.history;
  const stop = checkUntilTheyAct(() => {
    if (!isWanted() || window.location.pathname === homePath) return stop();
    if (window.history.state === state) return;
    state = window.history.state;
    goHome();
  });
  stopWithNextOpen(stop);
  return stop;
}

function checkUntilTheyAct(check: () => void) {
  const checking = setInterval(check, CHECK_MS);
  const giveUp = setTimeout(stop, HOME_MAX_WAIT_MS);

  function stopOnEnter(event: KeyboardEvent) {
    if (isKey(event, "Enter")) stop();
  }

  function stop() {
    clearInterval(checking);
    clearTimeout(giveUp);
    window.removeEventListener("click", stop, true);
    window.removeEventListener("keydown", stopOnEnter, true);
    window.removeEventListener("popstate", stop);
  }

  window.addEventListener("click", stop, true);
  window.addEventListener("keydown", stopOnEnter, true);
  window.addEventListener("popstate", stop);
  return stop;
}
