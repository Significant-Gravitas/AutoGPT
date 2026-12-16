import { getExpertTitle } from "@/services/experts/expert-role-label";
import { useContext } from "react";
import { useExpertMap } from "../../useExpertMap";
import { CopilotChatActionsContext } from "../CopilotChatActionsProvider/useCopilotChatActions";
import { str } from "./resultHelpers";

/** The title under an expert's name on a tool card: what the card carries,
 *  filled in from the viewer's roster. The public share page can't read the
 *  roster, so there the card's own fields are all it has. */
export function useCardExpertTitle(expert: Record<string, unknown> | null) {
  const chatSurface = useContext(CopilotChatActionsContext)?.chatSurface;
  const { expertsById } = useExpertMap(undefined, {
    enabled: chatSurface !== "share",
  });
  const id = expert ? str(expert, "id") : null;
  const rosterExpert = id ? expertsById.get(id) : undefined;
  return getExpertTitle(
    (expert && str(expert, "job_title")) ?? rosterExpert?.jobTitle,
    (expert && str(expert, "role")) ?? rosterExpert?.role,
  );
}
