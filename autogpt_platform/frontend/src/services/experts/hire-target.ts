import { create } from "zustand";

/** The person alone, in place of a team's id. */
export const JUST_YOU = "just-you";

interface HireTarget {
  orgID: string;
  /** Teams' ids, and `JUST_YOU`. */
  ids: string[];
}

interface HireTargetState {
  chosen: HireTarget | null;
  choose: (chosen: HireTarget) => void;
  forget: () => void;
}

/** Who the next hire in the Marketplace is for. It holds for every expert there
 *  until the person leaves the Marketplace, and changes no team elsewhere. */
export const useHireTargetStore = create<HireTargetState>((set) => ({
  chosen: null,
  choose: (chosen) => set({ chosen }),
  forget: () => set({ chosen: null }),
}));
