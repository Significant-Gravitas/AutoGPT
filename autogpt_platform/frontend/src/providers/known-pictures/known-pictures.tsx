"use client";

import { createContext, type ReactNode } from "react";

/** Whether a picture may be drawn from another site. */
export const OutsidePicturesContext = createContext(true);

interface Props {
  children: ReactNode;
}

/** Only pictures kept here are drawn inside: an expert whose picture isn't
 *  shows the default one, and a message or an output links to it. For pages
 *  that people other than the owner open. */
export function KnownPicturesOnly({ children }: Props) {
  return (
    <OutsidePicturesContext.Provider value={false}>
      {children}
    </OutsidePicturesContext.Provider>
  );
}
