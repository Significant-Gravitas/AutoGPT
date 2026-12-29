import { create } from "zustand";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";

interface NotAddedState {
  // The team made last whose people didn't all get in, if any.
  teamID: string | null;
  people: OrgMemberResponse[];
  setNotAdded: (teamID: string, people: OrgMemberResponse[]) => void;
}

/** Who was picked for a new team and couldn't be added, from the dialog that
 *  made it to the page it opens. */
export const useNotAddedStore = create<NotAddedState>((set) => ({
  teamID: null,
  people: [],
  setNotAdded: (teamID, people) => set({ teamID, people }),
}));
