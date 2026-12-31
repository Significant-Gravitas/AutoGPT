"use client";

import {
  createContext,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";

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
  /** Something is being connected, for whoever was chosen when it began. */
  isSettled: boolean;
  setIsSettled: (isSettled: boolean) => void;
  /** "Just you" is no answer. */
  isForOthers: boolean;
}

/** Has a dialog ask whose a new connection is going to be. */
export interface AskWhose {
  orgID: string;
  /** Answers the question before it is asked, for a team's own page. */
  preset: ConnectOwner | null;
  /** It is for a team's expert, which never uses anybody's own. */
  isForOthers?: boolean;
}

const ConnectOwnerContext = createContext<ConnectOwnerChoice | null>(null);

interface Props {
  orgID: string;
  owner: ConnectOwner;
  setOwner: (owner: ConnectOwner) => void;
  /** Nothing is chosen yet, as on a page that is about no team. */
  isAskedFirst: boolean;
  isForOthers: boolean;
  children: ReactNode;
}

/** Asks whose a new connection is going to be, in every form inside. */
export function ConnectOwnerProvider({
  orgID,
  owner,
  setOwner,
  isAskedFirst,
  isForOthers,
  children,
}: Props) {
  const owners = useConnectOwners(orgID);
  const [isAsking, setIsAsking] = useState(isAskedFirst);
  const [isSettled, setIsSettled] = useState(false);

  return (
    <ConnectOwnerContext.Provider
      value={{
        ...owners,
        owner,
        setOwner,
        isAsking,
        setIsAsking,
        isSettled,
        setIsSettled,
        isForOthers,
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

/** Its name, or "the team" or "this organization" for a long one. */
export function ownerInSentence(owner: ConnectOwner, article: "the" | "this") {
  return teamInSentence(
    owner.name,
    `${article} ${owner.kind === "team" ? "team" : "organization"}`,
  );
}

/** Whether somebody other than the person will use the connection. */
export function useIsForOthers() {
  const choice = useConnectOwner();
  return choice !== null && choice.owner.kind !== "you";
}

/** For whatever connects a service: says whether it is for others, and keeps
 *  the choice as it is while it runs. */
export function useConnectingFor({ isConnecting }: { isConnecting: boolean }) {
  const setIsSettled = useConnectOwner()?.setIsSettled;
  useEffect(() => {
    if (!isConnecting) return;
    setIsSettled?.(true);
    return () => setIsSettled?.(false);
  }, [isConnecting, setIsSettled]);
  return { isForOthers: useIsForOthers() };
}

/** What the button of a form says: "Sign in for Finance", or its own words. */
export function useConnectLabel(action: "Connect" | "Sign in", own: string) {
  const choice = useConnectOwner();
  return choice && choice.owner.kind !== "you"
    ? `${action} for ${ownerInSentence(choice.owner, "this")}`
    : own;
}
