import { router } from "expo-router";
import { Linking } from "react-native";

import { homeLinkTarget, type HomeLinkTarget } from "./helpers";

export function openHomeLink(href: string) {
  const target = homeLinkTarget(href);
  if (target) openLinkTarget(target);
}

export function openLinkTarget(target: HomeLinkTarget) {
  if (target.kind === "chat") {
    router.push(`/chat/${target.sessionID}`);
  } else if (target.kind === "team") {
    router.navigate("/team");
  } else {
    Linking.openURL(target.url).catch(() => undefined);
  }
}
