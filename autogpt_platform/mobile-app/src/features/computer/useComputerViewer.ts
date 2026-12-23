import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import type {
  ShouldStartLoadRequest,
  WebViewMessageEvent,
} from "react-native-webview/lib/WebViewTypes";

import { getDesktopPreviewStream } from "@/lib/api/expertActivity";

import {
  HIDE_KEYBOARD_SCRIPT,
  isViewerNavigation,
  previewToken,
  SHOW_KEYBOARD_SCRIPT,
  STREAM_ENDED_MESSAGE,
  streamPageURL,
} from "./helpers";

// The part of the web view the viewer drives.
interface ScreenHandle {
  injectJavaScript: (script: string) => void;
}

const viewerKeys = { stream: (link: string) => ["computer", "stream", link] as const };

export function useComputerViewer(link: string) {
  const [screen, setScreen] = useState<ScreenHandle | null>(null);
  const [isControlling, setIsControlling] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  // The page failed to load, or its stream ended after it did.
  const [hasEnded, setHasEnded] = useState(false);
  const token = previewToken(link);
  // The stream URL carries the computer's password: read fresh for each
  // opening, dropped on close, never persisted. Never refetched while open:
  // a new URL would reload the screen.
  const stream = useQuery({
    queryKey: viewerKeys.stream(link),
    queryFn: () => getDesktopPreviewStream(token ?? ""),
    enabled: token !== null,
    gcTime: 0,
    staleTime: Infinity,
    retry: false,
  });

  const streamURL = stream.data ? streamPageURL(stream.data.url) : null;
  // No headers: the app's bearer stays with the backend.
  const source = streamURL ? { uri: streamURL } : null;
  const hasFailed =
    token === null || stream.isError || (stream.isSuccess && streamURL === null) || hasEnded;

  function handleShouldStartLoad(request: ShouldStartLoadRequest) {
    return streamURL !== null && isViewerNavigation(request.url, streamURL);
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
