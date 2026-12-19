import { create } from "zustand";

interface FollowedRunState {
  /** Per page, the run each workflow shows once started from the page, by library id. */
  runs: Record<string, Record<string, string>>;
  follow(pageKey: string, libraryAgentID: string, runID: string): void;
}

// The most runs a page read takes (routes.py's RunIDs).
const MAX_FOLLOWED_RUNS = 6;

// Outlives the page: the library view remounts it when a first run swaps its layout.
export const useFollowedRunStore = create<FollowedRunState>((set, get) => ({
  runs: {},
  follow(pageKey, libraryAgentID, runID) {
    // Newest last, so the six a read sends are the latest even after a swap.
    const others = Object.entries(get().runs[pageKey] ?? {}).filter(
      ([id]) => id !== libraryAgentID,
    );
    set((state) => ({
      runs: {
        ...state.runs,
        [pageKey]: Object.fromEntries([...others, [libraryAgentID, runID]]),
      },
    }));
  },
}));

export function useFollowedRunIDs(pageKey: string) {
  const runs = useFollowedRunStore((s) => s.runs[pageKey]);
  return runs ? Object.values(runs).slice(-MAX_FOLLOWED_RUNS) : [];
}
