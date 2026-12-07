"use client";

import type { DirectoryEntry } from "@/app/api/__generated__/models/directoryEntry";
import type { DirectoryListResponse } from "@/app/api/__generated__/models/directoryListResponse";
import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import { useStableCallback } from "@/hooks/useStableCallback";
import { useEffect, useRef, useState } from "react";
import {
  canMakeFolders,
  makeLocalExecutorFolder,
  newFolderFailure,
} from "./helpers";

const NEW_FOLDER_NAME = "New Folder";
const COULD_NOT_MAKE = "Could not make the folder. Try again.";

interface Props {
  machine: ExecutorMachine | null;
  // The listing on show: a folder is made in the one it is open in.
  directory: DirectoryListResponse | null;
  isLoading: boolean;
  hasError: boolean;
  // The New Folder button, which is where the focus goes back to.
  buttonID: string;
  onMade: (folder: DirectoryEntry) => void;
  onStale: () => void;
  // The computer did not answer in time. The folder may have been made, and
  // the computer has let go of every reference this chooser holds.
  onTimedOut: () => void;
}

export function useNewFolder({
  machine,
  directory,
  isLoading,
  hasError,
  buttonID,
  onMade,
  onStale,
  onTimedOut,
}: Props) {
  // The name being typed, or null while no folder is being named.
  const [name, setName] = useState<string | null>(null);
  const [refusal, setRefusal] = useState<string | null>(null);
  const [isMaking, setIsMaking] = useState(false);
  const [needsUpdate, setNeedsUpdate] = useState(false);
  // Set when a name ends. The row the person was typing in goes with it, so
  // the focus is owed to the New Folder button once that can take it.
  const focusOwedRef = useRef(false);
  const openFolder = directory?.current ?? null;
  const canStart = !!openFolder && !hasError && !isLoading && name === null;

  useEffect(
    function returnFocusWhenANameEnds() {
      if (!focusOwedRef.current || !canStart) return;
      focusOwedRef.current = false;
      if (!focusIsTaken()) document.getElementById(buttonID)?.focus();
    },
    [canStart, buttonID],
  );

  // A name belongs to the folder it was started in: opening another folder,
  // closing the chooser or a reconnect lets go of it.
  const place =
    machine && directory && openFolder
      ? `${machine.connection_id}\n${directory.browse_id}\n${openFolder.directory_ref}`
      : null;
  const [shownPlace, setShownPlace] = useState<string | null>(null);
  if (place !== shownPlace) {
    setShownPlace(place);
    setName(null);
    setRefusal(null);
    setIsMaking(false);
    setNeedsUpdate(false);
  }
  const isStillAt = useStableCallback((asked: string) => asked === place);

  function start() {
    if (!canStart) return;
    if (!canMakeFolders(machine)) {
      setNeedsUpdate(true);
      return;
    }
    setRefusal(null);
    setName(NEW_FOLDER_NAME);
  }

  function endName() {
    setName(null);
    setRefusal(null);
    focusOwedRef.current = true;
  }

  function make() {
    if (!machine || !directory || !openFolder || !place) return;
    if (name === null || isMaking) return;
    const asked = place;
    setIsMaking(true);
    setRefusal(null);
    void makeLocalExecutorFolder(machine.machine_id, {
      expected_connection_id: machine.connection_id,
      browse_id: directory.browse_id,
      directory_ref: openFolder.directory_ref,
      name,
    })
      .then((made) => {
        if (!isStillAt(asked)) return;
        endName();
        onMade(made.created);
      })
      .catch((error: unknown) => {
        if (!isStillAt(asked)) return;
        const failure = newFolderFailure(error);
        if (failure.kind === "refused") setRefusal(failure.sentence);
        else if (failure.kind === "failed") setRefusal(COULD_NOT_MAKE);
        else if (failure.kind === "stale") onStale();
        else if (failure.kind === "timed-out") {
          endName();
          onTimedOut();
        } else {
          endName();
          setNeedsUpdate(true);
        }
      })
      .finally(() => {
        if (isStillAt(asked)) setIsMaking(false);
      });
  }

  return {
    name,
    setName,
    refusal,
    isMaking,
    needsUpdate,
    canStart,
    start,
    cancel: endName,
    make,
  };
}

// Whether the person has put the focus somewhere since the row went: it is
// theirs to keep.
function focusIsTaken() {
  const active = document.activeElement;
  return (
    !!active &&
    active !== document.body &&
    active.getAttribute("role") !== "dialog"
  );
}
