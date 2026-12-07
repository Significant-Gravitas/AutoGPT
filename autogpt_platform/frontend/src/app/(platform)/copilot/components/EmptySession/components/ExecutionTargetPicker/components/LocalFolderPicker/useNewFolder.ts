"use client";

import type { DirectoryEntry } from "@/app/api/__generated__/models/directoryEntry";
import type { DirectoryListResponse } from "@/app/api/__generated__/models/directoryListResponse";
import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import { useStableCallback } from "@/hooks/useStableCallback";
import { useEffect, useState } from "react";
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
}

export function useNewFolder({
  machine,
  directory,
  isLoading,
  hasError,
  buttonID,
  onMade,
  onStale,
}: Props) {
  // The name being typed, or null while no folder is being named.
  const [name, setName] = useState<string | null>(null);
  const [refusal, setRefusal] = useState<string | null>(null);
  const [isMaking, setIsMaking] = useState(false);
  const [needsUpdate, setNeedsUpdate] = useState(false);
  // How many names the person has let go of, by Cancel or by making the
  // folder. The row they were typing in goes with each, so the focus is put
  // on the New Folder button, which is there again by then.
  const [namesEnded, setNamesEnded] = useState(0);
  const openFolder = directory?.current ?? null;

  useEffect(
    function returnFocusWhenANameEnds() {
      if (namesEnded > 0) document.getElementById(buttonID)?.focus();
    },
    [namesEnded, buttonID],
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
    if (isLoading) return;
    if (!canMakeFolders(machine)) {
      setNeedsUpdate(true);
      return;
    }
    setRefusal(null);
    setName(NEW_FOLDER_NAME);
  }

  function cancel() {
    setName(null);
    setRefusal(null);
    setNamesEnded((count) => count + 1);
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
        setName(null);
        setNamesEnded((count) => count + 1);
        onMade(made.created);
      })
      .catch((error: unknown) => {
        if (!isStillAt(asked)) return;
        const failure = newFolderFailure(error);
        if (failure.kind === "refused") setRefusal(failure.sentence);
        else if (failure.kind === "failed") setRefusal(COULD_NOT_MAKE);
        else if (failure.kind === "stale") onStale();
        else {
          setName(null);
          setNamesEnded((count) => count + 1);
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
    canStart: !!openFolder && !hasError && name === null,
    start,
    cancel,
    make,
  };
}
