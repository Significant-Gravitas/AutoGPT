import { expect, it, vi } from "vitest";

import FilesPage from "@/app/(platform)/artifacts/page";
import { APIKeyListSkeleton } from "@/app/(platform)/settings/api-keys/components/APIKeyListSkeleton/APIKeyListSkeleton";
import SettingsLayout from "@/app/(platform)/settings/layout";
import TourPage from "@/app/(public)/tour/chat/page";
import { FadeIn } from "@/components/atoms/FadeIn/FadeIn";
import { RevealItem } from "@/components/atoms/Reveal/Reveal";
import { AppSidebar } from "@/components/layout/AppSidebar/AppSidebar";
import {
  expectToRest,
  loadWithReducedMotion,
} from "@/tests/integrations/reduced-motion";

// The server can't know that somebody asked for less motion, so its HTML holds
// the start of every entrance. The browser knows from its first render on.
const isReduced = vi.hoisted(() => ({ current: false }));
vi.mock("framer-motion", async (importOriginal) => ({
  ...(await importOriginal<typeof import("framer-motion")>()),
  useReducedMotion: () => isReduced.current,
}));

it.each([
  ["the sidebar", <AppSidebar key="it" />],
  ["the tour", <TourPage key="it" />],
  ["Files", <FilesPage key="it" />],
  ["the settings' navigation", <SettingsLayout key="it">Hello</SettingsLayout>],
  ["a loading list of API keys", <APIKeyListSkeleton key="it" />],
  ["Reveal", <RevealItem key="it">Hello</RevealItem>],
  [
    "Reveal without its blur",
    <RevealItem key="it" blur={false}>
      Hello
    </RevealItem>,
  ],
  ["FadeIn", <FadeIn key="it">Hello</FadeIn>],
])("%s comes to rest with reduced motion", async (_, piece) => {
  const { sent, container } = await loadWithReducedMotion(piece, isReduced);
  expect(sent).not.toEqual([]);
  await expectToRest(container);
});
