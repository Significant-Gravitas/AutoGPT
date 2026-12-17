import { useContext, useState } from "react";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import {
  type AutopilotMode,
  DEFAULT_AUTOPILOT_MODE,
  useAutopilotModeChoice,
  useAutopilotModeStore,
} from "../../../../autopilotModeStore";
import { CopilotChatActionsContext } from "../../../CopilotChatActionsProvider/useCopilotChatActions";
import { isAutopilotMode, modeOptions } from "./helpers";

interface Args {
  sessionId: string | null;
  persistedMode: AutopilotMode | null;
}

export function useAutopilotModeSelector({ sessionId, persistedMode }: Args) {
  const choice = useAutopilotModeChoice(sessionId);
  const choose = useAutopilotModeStore((state) => state.choose);
  const actions = useContext(CopilotChatActionsContext);
  const tasksOn = useGetFlag(Flag.EXPERT_TASKS) === true;
  const [isConfirmOpen, setIsConfirmOpen] = useState(false);
  const mode = choice ?? persistedMode ?? DEFAULT_AUTOPILOT_MODE;

  function selectMode(value: string) {
    if (!isAutopilotMode(value) || value === mode) return;
    if (value === "unsupervised") {
      setIsConfirmOpen(true);
      return;
    }
    choose(sessionId, value);
  }

  function confirmUnsupervised() {
    choose(sessionId, "unsupervised");
    setIsConfirmOpen(false);
  }

  function cancelUnsupervised() {
    setIsConfirmOpen(false);
  }

  return {
    mode,
    options: modeOptions(tasksOn),
    isDefault: mode === DEFAULT_AUTOPILOT_MODE,
    selectMode,
    isConfirmOpen,
    confirmUnsupervised,
    cancelUnsupervised,
    assistantName: actions?.assistantName ?? "Otto",
  };
}
