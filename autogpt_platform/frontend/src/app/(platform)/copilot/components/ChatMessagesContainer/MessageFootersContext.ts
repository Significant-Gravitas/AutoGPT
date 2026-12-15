"use client";

import { createContext } from "react";

/** Whether each message shows its footer: the turn's time and work, and its
 *  copy, feedback and read-aloud buttons. A surface that is not a chat of
 *  its own, such as the onboarding interview, leaves them off. */
export const MessageFootersContext = createContext(true);
