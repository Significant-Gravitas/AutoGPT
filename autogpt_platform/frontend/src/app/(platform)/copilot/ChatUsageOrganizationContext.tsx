"use client";

import { createContext, useContext } from "react";

/** The organization whose usage and plan the chat runs on
 *  (`useUsageExperience`), known from the chat's link before the chat itself
 *  loads: null for the person's own. */
export const ChatUsageOrganizationContext = createContext<
  string | null | undefined
>(undefined);

/** Undefined outside a chat, where the open workspace's usage counts. */
export function useChatUsageOrganization() {
  return useContext(ChatUsageOrganizationContext);
}
