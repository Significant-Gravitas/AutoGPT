"use client";

import { createContext, useContext, useState, type ReactNode } from "react";

import { teamInSentence } from "@/app/(platform)/teams/helpers";

import { useConnectOwners } from "./useConnectOwners";

/** Whose a new connection will be: the person's, a team's, or the whole
 *  organization's. */
export interface ConnectOwner {
  kind: "you" | "team" | "organization";
  id: string;
  name: string;
  memberCount: number | null;
}

export const JUST_YOU: ConnectOwner = {
  kind: "you",
  id: "you",
  name: "Just you",
  memberCount: null,
};

interface ConnectOwnerChoice extends ReturnType<typeof useConnectOwners> {
  owner: ConnectOwner;
  setOwner: (owner: ConnectOwner) => void;
  /** The choices are open, rather than one row that says what was chosen. */
  isAsking: boolean;
  setIsAsking: (isAsking: boolean) => void;
  isForOthers: boolean;
  orgID: string;
}

const ConnectOwnerContext = createContext<ConnectOwnerChoice | null>(null);

export interface AskWhose {
  orgID: string;
  /** Answers the question before it is asked, for a team's own page. */
  preset: ConnectOwner | null;
  /** It is for a team's expert, which never uses anybody's own. */
  isForOthers?: boolean;
}

interface Props extends AskWhose {
  onChange: (owner: ConnectOwner) => void;
  children: ReactNode;
}

/** Asks whose a new connection is going to be, in every form inside. */
export function ConnectOwnerProvider({
  orgID,
  preset,
  isForOthers = false,
  onChange,
  children,
}: Props) {
  const owners = useConnectOwners(orgID);
  const [owner, setOwner] = useState(preset ?? JUST_YOU);
  const [isAsking, setIsAsking] = useState(preset === null);

  return (
    <ConnectOwnerContext.Provider
      value={{
        ...owners,
        owner,
        setOwner: (next) => {
          setOwner(next);
          onChange(next);
        },
        isAsking,
        setIsAsking,
        isForOthers,
        orgID,
      }}
    >
      {children}
    </ConnectOwnerContext.Provider>
  );
}

/** Null where nobody asks: a connection is the person's own then. */
export function useConnectOwner() {
  return useContext(ConnectOwnerContext);
}

/** Whether somebody other than the person will use the connection. */
export function useIsForOthers() {
  const choice = useConnectOwner();
  return choice !== null && choice.owner.kind !== "you";
}

/** What the button of a form says: "Sign in for Finance", or its own words. */
export function useConnectLabel(action: "Connect" | "Sign in", own: string) {
  const choice = useConnectOwner();
  return choice && choice.owner.kind !== "you"
    ? `${action} for ${teamInSentence(choice.owner.name)}`
    : own;
}
