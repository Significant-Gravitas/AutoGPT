"use client";

import {
  createContext,
  useContext,
  useEffect,
  useState,
  type Dispatch,
  type ReactNode,
  type SetStateAction,
} from "react";

import { teamInSentence } from "@/app/(platform)/teams/helpers";

import { useConnectOwners } from "./useConnectOwners";
import { useSignInAsks } from "./useSignInAsks";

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

interface ConnectOwnerChoice
  extends
    ReturnType<typeof useConnectOwners>,
    ReturnType<typeof useSignInAsks> {
  owner: ConnectOwner;
  setOwner: (owner: ConnectOwner) => void;
  /** The choices are open, rather than one row that says what was chosen. */
  isAsking: boolean;
  setIsAsking: (isAsking: boolean) => void;
  /** Something is being connected, for whoever was chosen when it began. */
  isSettled: boolean;
  ownListRead: () => Promise<void>;
  /** "Just you" is no answer. */
  isForOthers: boolean;
  orgID: string;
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

// Apart from the question: what begins before somebody asks is counted too, so
// that the choice stays shut until it has ended.
const RunningContext = createContext<
  Dispatch<SetStateAction<number>> | undefined
>(undefined);

interface Props {
  /** Undefined where nobody asks. That can change while a form is open: the
   *  company opens late. */
  askWhose: AskWhose | undefined;
  owner: ConnectOwner;
  setOwner: (owner: ConnectOwner) => void;
  /** How many connections are being made. The dialog counts them, because a
   *  form can be gone before what it sent is answered. */
  running: number;
  setRunning: Dispatch<SetStateAction<number>>;
  ownListRead: () => Promise<void>;
  children: ReactNode;
}

/** Asks whose a new connection is going to be, in every form inside. It stands
 *  around them also where nobody asks, so that a form keeps what was typed when
 *  somebody begins to. */
export function ConnectOwnerProvider({
  askWhose,
  owner,
  setOwner,
  running,
  setRunning,
  ownListRead,
  children,
}: Props) {
  const orgID = askWhose?.orgID ?? "";
  const owners = useConnectOwners(orgID);
  const asks = useSignInAsks(orgID, owner);
  const [opened, setOpened] = useState<boolean | null>(null);
  const choice = askWhose && {
    ...owners,
    ...asks,
    owner,
    setOwner,
    // Nothing is chosen yet on a page that is about no team.
    isAsking: opened ?? askWhose.preset === null,
    setIsAsking: setOpened,
    isForOthers: askWhose.isForOthers ?? false,
    isSettled: running > 0,
    ownListRead,
    orgID,
  };

  return (
    <RunningContext.Provider value={setRunning}>
      <ConnectOwnerContext.Provider value={choice ?? null}>
        {children}
      </ConnectOwnerContext.Provider>
    </RunningContext.Provider>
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
 *  the choice as it is from `hold()` until what that returns is called, also
 *  when the form is gone by then. */
export function useConnectingFor() {
  const choice = useConnectOwner();
  const setRunning = useContext(RunningContext);
  const isForOthers = useIsForOthers();
  return {
    isForOthers,
    hold: () => holdChoice(setRunning),
    /** What to ask the service for, when it is for others. */
    scopesToAsk: async (provider: string) => choice?.scopesToAsk(provider),
    /** To wait for before the server makes the connection. */
    readyToMake: async () => {
      if (isForOthers) await choice?.ownListRead();
    },
  };
}

/** The same, for a wait that ends with the form. */
export function useHoldWhile(isWaiting: boolean) {
  const setRunning = useContext(RunningContext);
  useEffect(() => {
    if (isWaiting) return holdChoice(setRunning);
  }, [isWaiting, setRunning]);
}

function holdChoice(setRunning?: Dispatch<SetStateAction<number>>) {
  let isHeld = true;
  setRunning?.((count) => count + 1);
  return function release() {
    if (!isHeld) return;
    isHeld = false;
    setRunning?.((count) => count - 1);
  };
}

/** What the button of a form says: "Sign in for Finance", or its own words. */
export function useConnectLabel(action: "Connect" | "Sign in", own: string) {
  const choice = useConnectOwner();
  return choice && choice.owner.kind !== "you"
    ? `${action} for ${ownerInSentence(choice.owner, "this")}`
    : own;
}
