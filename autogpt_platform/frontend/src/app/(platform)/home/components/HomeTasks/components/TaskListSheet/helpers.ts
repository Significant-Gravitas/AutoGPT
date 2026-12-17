import type {
  HomeFinishedTaskView,
  HomeScheduledTaskView,
  HomeTasksView,
  HomeTrialReceiptView,
} from "../../types";

interface ListSheet<T> {
  title: string;
  description: string;
  note?: string;
  empty: string;
  rows: T[];
}

interface WorkList<T> {
  /** What the link under the team row counts. */
  count: number;
  sheet: ListSheet<T>;
}

/** The finished and the repeating work, as the links under the team row
 *  count it and their sheets list it. While the trial receipt leads, both
 *  are the receipt's: its counts over the trial and the rows it sent, so
 *  the card, its "See all" and the links agree. */
export function getWorkLists(
  view: HomeTasksView,
  receipt: HomeTrialReceiptView | null,
): {
  finished: WorkList<HomeFinishedTaskView>;
  scheduled: WorkList<HomeScheduledTaskView>;
} {
  if (receipt) return getReceiptLists(receipt);
  return {
    finished: {
      count: view.finishedThisWeek,
      sheet: {
        title: "Finished this week",
        description: "Tasks your team finished this week",
        empty: "Nothing finished this week yet.",
        rows: view.finished,
      },
    },
    scheduled: {
      count: view.scheduled.length,
      sheet: { ...ALWAYS_ON, rows: view.scheduled },
    },
  };
}

const ALWAYS_ON = {
  title: "Always on",
  description: "Repeating tasks, with when each runs next",
  note: "Repeating tasks. One row each, however often they run.",
  empty: "Nothing repeats yet.",
};

function getReceiptLists(receipt: HomeTrialReceiptView) {
  const finished = receipt.finishedTasks;
  const scheduled = receipt.scheduledTasks;
  return {
    finished: {
      count: receipt.finished,
      sheet: {
        title: "Finished during your trial",
        description: "Tasks your team finished since your trial started",
        note:
          finished.length < receipt.finished
            ? `The newest ${finished.length} of ${receipt.finished}.`
            : undefined,
        empty: "Nothing finished during your trial yet.",
        rows: finished,
      },
    },
    scheduled: {
      count: receipt.scheduled,
      sheet: {
        ...ALWAYS_ON,
        note:
          scheduled.length < receipt.scheduled
            ? `The first ${scheduled.length} of ${receipt.scheduled} set up.`
            : ALWAYS_ON.note,
        rows: scheduled,
      },
    },
  };
}
