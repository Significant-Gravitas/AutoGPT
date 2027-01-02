import { useContext } from "react";

import {
  getExpertsLabels,
  useExpertsLabels,
} from "@/services/experts/experts-label";

import { CopilotChatActionsContext } from "./components/CopilotChatActionsProvider/useCopilotChatActions";

/** `useExpertsLabels` for what a chat shows. In a shared chat the experts are
 *  the owner's, not the reader's, so the reader's own switch doesn't count and
 *  nothing there says "one of your experts". */
export function useChatExpertsLabels() {
  const own = useExpertsLabels();
  const isShared =
    useContext(CopilotChatActionsContext)?.chatSurface === "share";
  return isShared ? getExpertsLabels(false) : own;
}
