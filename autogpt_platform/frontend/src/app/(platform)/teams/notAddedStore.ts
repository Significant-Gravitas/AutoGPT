import { create } from "zustand";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";

interface NotAdded {
  people: OrgMemberResponse[];
  // When the team was made: how many were in it, and were to be, whoever made
  // it included.
  added: number;
  total: number;
}

interface NotAddedState {
  // By team ID, as a retry in one team can end once another team is made.
  notAdded: Record<string, NotAdded>;
  setNotAdded: (teamID: string, notAdded: NotAdded) => void;
  /** Once some of them are in, or needn't be. */
  keepNotAdded: (teamID: string, people: OrgMemberResponse[]) => void;
}

/** Who was picked for a new team and couldn't be added, from the dialog that
 *  made it to the page it opens. */
export const useNotAddedStore = create<NotAddedState>((set) => ({
  notAdded: {},
  setNotAdded: (teamID, notAdded) =>
    set((state) => ({ notAdded: { ...state.notAdded, [teamID]: notAdded } })),
  keepNotAdded: (teamID, people) =>
    set((state) => {
      const entry = state.notAdded[teamID];
      if (!entry) return state;
      return {
        notAdded: { ...state.notAdded, [teamID]: { ...entry, people } },
      };
    }),
}));
