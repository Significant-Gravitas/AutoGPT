import { create } from "zustand";
import type { TaskStatusTone } from "./components/TaskStatusDot/TaskStatusDot";

/** What the chip above the message box shows of a chat's newest open task. */
export interface TaskChipFacts {
  taskId: string;
  /** What the task needs or how far it got ("Needs you", "1 of 3 done"),
   *  shown first and whole; null when there is neither. */
  lead: string | null;
  /** The task's title, the part a narrow screen cuts short. */
  title: string;
  /** Both as one line, lead first: "Needs you: Follow up on 10 open
   *  quotes". The chip's name for a screen reader. */
  label: string;
  tone: TaskStatusTone;
  /** A turn works on it now: a working dot pulses. */
  live: boolean;
}

interface JumpAsk {
  sessionId: string;
  taskId: string;
}

interface TaskChipStore {
  /** By chat: the chat's transcript writes it, its composer reads it. */
  chips: Record<string, TaskChipFacts>;
  /** A chip picked and not yet taken up by its chat's transcript. */
  jumpAsked: JumpAsk | null;
  show: (sessionId: string, chip: TaskChipFacts | null) => void;
  askJump: (sessionId: string, taskId: string) => void;
  takeJump: () => void;
}

// The transcript (which knows the tasks) and the composer (which shows the
// chip) are siblings in ChatContainer, so the chip travels through here.
export const useTaskChipStore = create<TaskChipStore>((set) => ({
  chips: {},
  jumpAsked: null,
  show(sessionId, chip) {
    set((state) => {
      const current = state.chips[sessionId];
      if (!chip) {
        if (!current) return state;
        const chips = { ...state.chips };
        delete chips[sessionId];
        return { chips };
      }
      if (current && sameChip(current, chip)) return state;
      return { chips: { ...state.chips, [sessionId]: chip } };
    });
  },
  askJump(sessionId, taskId) {
    set({ jumpAsked: { sessionId, taskId } });
  },
  takeJump() {
    set({ jumpAsked: null });
  },
}));

function sameChip(a: TaskChipFacts, b: TaskChipFacts) {
  return (
    a.taskId === b.taskId &&
    a.label === b.label &&
    a.tone === b.tone &&
    a.live === b.live
  );
}
