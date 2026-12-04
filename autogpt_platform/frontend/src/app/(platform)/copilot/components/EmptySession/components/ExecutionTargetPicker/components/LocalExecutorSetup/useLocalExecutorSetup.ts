"use client";

import { environment } from "@/services/environment";
import { useQuery } from "@tanstack/react-query";
import { useState, useSyncExternalStore } from "react";
import {
  computerSystemFrom,
  fetchWindowsApp,
  isComputerSystem,
  localExecutorDeployment,
  windowsAppDownload,
  type ComputerSystem,
} from "./helpers";

// A release's downloads arrive a few minutes after it is published.
const WINDOWS_APP_LOOK_AGAIN_MS = 60 * 1000;

function subscribeToNothing() {
  return () => {};
}

function readOrigin() {
  return window.location.origin;
}

function readUserAgent() {
  return window.navigator.userAgent;
}

function readNothing() {
  return null;
}

export function useLocalExecutorSetup() {
  // The pairing commands name this page's origin, which the server render
  // cannot know; it renders without them and the browser fills them in.
  const origin = useSyncExternalStore(
    subscribeToNothing,
    readOrigin,
    readNothing,
  );
  const userAgent = useSyncExternalStore(
    subscribeToNothing,
    readUserAgent,
    readNothing,
  );
  const [chosenSystem, setChosenSystem] = useState<ComputerSystem | null>(null);
  const system = chosenSystem ?? computerSystemFrom(userAgent ?? "");
  const deployment = origin
    ? localExecutorDeployment(environment.getAGPTServerApiUrl(), origin)
    : null;

  // Over plain HTTP from another computer the card offers no download, so
  // nothing asks whether there is one.
  const offersTheWindowsApp =
    system === "windows" && deployment?.installCommands !== null;

  const { data: windowsApp } = useQuery({
    queryKey: ["local-pc", "windows-app"],
    queryFn: ({ signal }) => fetchWindowsApp(signal),
    enabled: offersTheWindowsApp,
    staleTime: WINDOWS_APP_LOOK_AGAIN_MS,
    refetchInterval: (query) =>
      query.state.data?.state === "not-yet" ? WINDOWS_APP_LOOK_AGAIN_MS : false,
    retry: false,
  });

  function chooseSystem(value: string) {
    if (isComputerSystem(value)) setChosenSystem(value);
  }

  return {
    deployment,
    system,
    chooseSystem,
    windowsAppDownload: windowsAppDownload(windowsApp),
  };
}
