import { create } from "zustand";

interface PlanCardState {
  /** Whether Home shows a card about the plan. Null until it knows, and off
   *  Home. */
  isShown: boolean | null;
}

// The page's bar is outside of Home's content, and gives way to the card.
export const usePlanCardStore = create<PlanCardState>(() => ({
  isShown: null,
}));
