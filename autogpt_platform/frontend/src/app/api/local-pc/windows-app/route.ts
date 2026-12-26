import { NextResponse } from "next/server";
import {
  WINDOWS_APP_CACHE_CONTROL,
  WINDOWS_APP_KEPT_FOR_MS,
  WINDOWS_APP_LOOK_TIMEOUT_MS,
  WINDOWS_APP_NEWEST,
  WINDOWS_APP_NOT_KEPT,
  checksumsBeside,
  windowsAppOfARelease,
  type WindowsApp,
} from "./helpers";

// Asked of GitHub when a card asks, never when the frontend is built.
export const dynamic = "force-dynamic";

// GitHub's last answer, and the look that is under way. A deployment may have
// no cache in front of it, and every card that opened would then ask GitHub
// each time: GitHub limits how often one address may ask, and past that limit
// every card is told "unknown". They are this module's own, not Next's fetch
// cache: that keeps one fetch at a time and only an answer of 200, where this
// is a few looks that end in a 302 or a 404, and a failed one must not be
// kept.
let kept: { answer: WindowsApp; until: number } | null = null;
let looking: Promise<WindowsApp> | null = null;

// Whether the newest release has the Local PC app for Windows yet, for the
// setup card: it offers the download only where there is one.
export async function GET() {
  const answer = await windowsApp();
  return NextResponse.json(answer, {
    headers: {
      "Cache-Control":
        answer.state === "unknown"
          ? WINDOWS_APP_NOT_KEPT
          : WINDOWS_APP_CACHE_CONTROL,
    },
  });
}

// GitHub is asked once for everyone who asks within the minute, and for
// everyone who asks while it is being asked.
async function windowsApp() {
  if (kept && Date.now() < kept.until) return kept.answer;
  looking ??= newestWindowsApp()
    .then((answer) => {
      kept =
        answer.state === "unknown"
          ? null
          : { answer, until: Date.now() + WINDOWS_APP_KEPT_FOR_MS };
      return answer;
    })
    .finally(() => {
      looking = null;
    });
  return looking;
}

async function newestWindowsApp(): Promise<WindowsApp> {
  try {
    const newest = await look(WINDOWS_APP_NEWEST);
    const file = windowsAppOfARelease(newest.headers.get("location"));
    if (newest.status !== 302 || !file) return { state: "unknown" };

    // GitHub redirects a file that is there to its storage, and answers 404
    // for one that is not.
    for (const part of [checksumsBeside(file), file]) {
      const { status } = await look(part);
      if (status === 404) return { state: "not-yet" };
      if (status !== 302 && status !== 200) return { state: "unknown" };
    }
    return { state: "available", url: file };
  } catch {
    return { state: "unknown" };
  }
}

// HEAD, and no redirect followed: the file itself is never fetched.
function look(address: string) {
  return fetch(address, {
    method: "HEAD",
    redirect: "manual",
    cache: "no-store",
    signal: AbortSignal.timeout(WINDOWS_APP_LOOK_TIMEOUT_MS),
  });
}
