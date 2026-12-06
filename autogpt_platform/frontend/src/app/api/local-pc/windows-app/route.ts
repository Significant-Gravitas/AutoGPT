import { NextResponse } from "next/server";
import {
  WINDOWS_APP_CACHE_CONTROL,
  WINDOWS_APP_LOOK_TIMEOUT_MS,
  WINDOWS_APP_NEWEST,
  windowsAppOfARelease,
  type WindowsApp,
} from "./helpers";

// Whether the newest release has the Local PC app for Windows yet, for the
// setup card: it offers the download only where there is one.
export async function GET() {
  return NextResponse.json(await newestWindowsApp(), {
    headers: { "Cache-Control": WINDOWS_APP_CACHE_CONTROL },
  });
}

async function newestWindowsApp(): Promise<WindowsApp> {
  try {
    const newest = await look(WINDOWS_APP_NEWEST);
    const file = windowsAppOfARelease(newest.headers.get("location"));
    if (newest.status !== 302 || !file) return { state: "unknown" };

    // GitHub redirects a file that is there to its storage, and answers 404
    // for one that is not.
    const there = await look(file);
    if (there.status === 404) return { state: "not-yet" };
    if (there.status === 302 || there.status === 200) {
      return { state: "available", url: file };
    }
    return { state: "unknown" };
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
