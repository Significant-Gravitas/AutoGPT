import { create } from "zustand";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";

interface NotAddedState {
  // By team ID, as a retry in one team can end once another team is made.
  notAdded: Record<string, OrgMemberResponse[]>;
  setNotAdded: (teamID: string, people: OrgMemberResponse[]) => void;
}

/** Who was picked for a new team and couldn't be added, from the dialog that
 *  made it to the page it opens. */
export const useNotAddedStore = create<NotAddedState>((set) => ({
  notAdded: {},
  setNotAdded: (teamID, people) =>
    set((state) => ({ notAdded: { ...state.notAdded, [teamID]: people } })),
}));
