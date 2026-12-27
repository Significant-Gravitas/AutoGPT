"use client";

import { createContext, type ReactNode } from "react";

/** Whether a picture may be drawn from another site. */
export const OutsidePicturesContext = createContext(true);

/** Whether a diagram is drawn. One can name an address in many ways, so where
 *  nobody else limits what it loads, it shows as its text. */
export const DiagramsContext = createContext(true);

interface Props {
  children: ReactNode;
}

/** Only pictures kept here are drawn inside: an expert whose picture isn't
 *  shows the default one, and a message or an output links to it. For pages
 *  that people other than the owner open. Diagrams are drawn: what one can load
 *  there is limited by the page's policy (`lib/share/page-policy.ts`). */
export function KnownPicturesOnly({ children }: Props) {
  return (
    <OutsidePicturesContext.Provider value={false}>
      {children}
    </OutsidePicturesContext.Provider>
  );
}

interface RoutineRunMediaProps extends Props {
  /** Off only where the same place also draws other chats, for those. */
  isRun?: boolean;
}

/** Goes around whatever draws a run of a team expert's routine: its messages,
 *  or a result in a list. Nobody watched the run write it, so showing it
 *  asks no other site for anything. */
export function RoutineRunMedia({
  isRun = true,
  children,
}: RoutineRunMediaProps) {
  return (
    <OutsidePicturesContext.Provider value={!isRun}>
      <DiagramsContext.Provider value={!isRun}>
        {children}
      </DiagramsContext.Provider>
    </OutsidePicturesContext.Provider>
  );
}
