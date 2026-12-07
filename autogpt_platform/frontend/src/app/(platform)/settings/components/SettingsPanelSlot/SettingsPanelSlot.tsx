"use client";

import { createContext, useContext, type ReactNode } from "react";
import { createPortal } from "react-dom";

// The settings row (section menu, then the page): a page's docked panel joins
// it as the last item, so the panel pushes the page instead of covering it.
const SettingsPanelRowContext = createContext<HTMLElement | null>(null);

export const SettingsPanelRowProvider = SettingsPanelRowContext.Provider;

interface Props {
  children: ReactNode;
}

// Renders a page's docked panel into the settings row. Outside the settings
// layout (a page rendered on its own) it renders in place.
export function SettingsPanelSlot({ children }: Props) {
  const row = useContext(SettingsPanelRowContext);
  if (!row) return <>{children}</>;
  return createPortal(children, row);
}
