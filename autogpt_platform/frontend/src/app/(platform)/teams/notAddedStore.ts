import { create } from "zustand";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";

interface NotAdded {
  people: OrgMemberResponse[];
  // How many the team was to have, whoever made it included.
  total: number;
}

interface NotAddedState {
  // By team ID, as a retry in one team can end once another team is made.
  notAdded: Record<string, NotAdded>;
  setNotAdded: (teamID: string, notAdded: NotAdded) => void;
}

/** Who was picked for a new team and couldn't be added, from the dialog that
 *  made it to the page it opens. */
export const useNotAddedStore = create<NotAddedState>((set) => ({
  notAdded: {},
  setNotAdded: (teamID, notAdded) =>
    set((state) => ({ notAdded: { ...state.notAdded, [teamID]: notAdded } })),
}));
