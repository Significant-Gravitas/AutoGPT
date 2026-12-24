"use client";

import { createContext, type ReactNode } from "react";

export const PreviewsOnOwnPageContext = createContext(false);

interface Props {
  children: ReactNode;
}

/** HTML previews inside load in a page of their own (`lib/share/preview-page.ts`),
 *  for a page whose policy they shouldn't be held to. */
export function PreviewsOnOwnPage({ children }: Props) {
  return (
    <PreviewsOnOwnPageContext.Provider value={true}>
      {children}
    </PreviewsOnOwnPageContext.Provider>
  );
}
