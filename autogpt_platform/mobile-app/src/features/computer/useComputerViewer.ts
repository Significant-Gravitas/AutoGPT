import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import type { ShouldStartLoadRequest } from "react-native-webview/lib/WebViewTypes";

import { authHeaders } from "@/lib/api/client";
import { API_URL } from "@/lib/env";

import {
  HIDE_KEYBOARD_SCRIPT,
  isViewerNavigation,
  previewURL,
  SHOW_KEYBOARD_SCRIPT,
} from "./helpers";

// The part of the web view the viewer drives.
interface ScreenHandle {
  injectJavaScript: (script: string) => void;
}

const viewerKeys = { headers: ["computer", "viewer-headers"] as const };

export function useComputerViewer(link: string) {
  const [screen, setScreen] = useState<ScreenHandle | null>(null);
  const [isControlling, setIsControlling] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [hasLoadFailed, setHasLoadFailed] = useState(false);
  const uri = previewURL(link, API_URL);
  // Read fresh for each opening and dropped on close. Never refetched while
  // open: a new token would change the source and reload the screen.
  const headers = useQuery({
    queryKey: viewerKeys.headers,
    queryFn: authHeaders,
    enabled: uri !== null,
    gcTime: 0,
    staleTime: Infinity,
    retry: false,
  });

  const source = uri && headers.data ? { uri, headers: headers.data } : null;
  const hasFailed = uri === null || headers.isError || hasLoadFailed;

  function handleShouldStartLoad(request: ShouldStartLoadRequest) {
    return uri !== null && isViewerNavigation(request.url, uri);
  }

  function handleLoadEnd() {
    setIsLoading(false);
  }

  function handleLoadFailed() {
    setHasLoadFailed(true);
  }

  function takeControl() {
    setIsControlling(true);
  }

  function handBack() {
    screen?.injectJavaScript(HIDE_KEYBOARD_SCRIPT);
    setIsControlling(false);
  }

  function showKeyboard() {
    screen?.injectJavaScript(SHOW_KEYBOARD_SCRIPT);
  }

  return {
    attachScreen: setScreen,
    source,
    isLoading: !hasFailed && (source === null || isLoading),
    hasFailed,
    isControlling,
    handleShouldStartLoad,
    handleLoadEnd,
    handleLoadFailed,
    takeControl,
    handBack,
    showKeyboard,
  };
}
