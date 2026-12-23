"use client";

import { createContext, type ReactNode } from "react";

/** Whether an expert's picture may come from another site. */
export const OutsidePicturesContext = createContext(true);

interface Props {
  children: ReactNode;
}

/** Experts inside show a picture kept here, or the default one. For pages
 *  that people other than the expert's owner open. */
export function KnownPicturesOnly({ children }: Props) {
  return (
    <OutsidePicturesContext.Provider value={false}>
      {children}
    </OutsidePicturesContext.Provider>
  );
}
