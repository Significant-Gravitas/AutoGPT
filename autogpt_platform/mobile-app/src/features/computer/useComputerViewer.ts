import { useQuery } from "@tanstack/react-query";
import { useRef, useState } from "react";
import type {
  ShouldStartLoadRequest,
  WebViewMessageEvent,
} from "react-native-webview/lib/WebViewTypes";

import { authHeaders } from "@/lib/api/client";
import { API_URL } from "@/lib/env";

import {
  HIDE_KEYBOARD_SCRIPT,
  previewURL,
  SHOW_KEYBOARD_SCRIPT,
  STREAM_ENDED_MESSAGE,
  viewerNavigation,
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
  // The page failed to load, or its stream ended after it did.
  const [hasEnded, setHasEnded] = useState(false);
  // Read and written while the web view decides, never rendered.
  const streamOrigin = useRef<string | null>(null);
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
  const hasFailed = uri === null || headers.isError || hasEnded;

  function handleShouldStartLoad(request: ShouldStartLoadRequest) {
    if (uri === null) return false;
    const navigation = viewerNavigation(request.url, uri, streamOrigin.current);
    streamOrigin.current = navigation.streamOrigin;
    return navigation.isAllowed;
  }

  function handleLoadEnd() {
    setIsLoading(false);
  }

  function handleLoadFailed() {
    setHasEnded(true);
  }

  function handleMessage(event: WebViewMessageEvent) {
    if (event.nativeEvent.data === STREAM_ENDED_MESSAGE) setHasEnded(true);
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
    handleMessage,
    takeControl,
    handBack,
    showKeyboard,
  };
}
