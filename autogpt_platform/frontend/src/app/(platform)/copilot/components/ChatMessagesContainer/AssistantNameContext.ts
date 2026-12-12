"use client";

import { createContext } from "react";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";

/** Who the chat's answers go to: the Expert in an Expert's chat, else Otto. */
export const AssistantNameContext = createContext(AUTOPILOT_NAME);
