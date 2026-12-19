"use client";

import { environment } from "@/services/environment";
import { useEffect } from "react";
import { COOKIEBOT_SCRIPT_ID, COOKIEBOT_SCRIPT_URL } from "./cookiebot";
import { readPwCookiebotCBID } from "./pw-cookiebot";

/**
 * Playwright builds only: loads uc.js for the domain group a journey names
 * (pw-cookiebot.ts) once the page has hydrated, with the attributes the root
 * layout gives a build's own, so the journey's cookie changes no
 * server-rendered HTML. The Consent Mode defaults stay the build's: a
 * journey's build has no Google tag for them to reach.
 */
export function PwCookiebot() {
  useEffect(() => {
    const cbid = readPwCookiebotCBID(document.cookie);
    if (!cbid || environment.getCookiebotCBID()) return;
    if (document.getElementById(COOKIEBOT_SCRIPT_ID)) return;
    const script = document.createElement("script");
    script.id = COOKIEBOT_SCRIPT_ID;
    script.src = COOKIEBOT_SCRIPT_URL;
    script.dataset.cbid = cbid;
    const regions = environment.getCookiebotGeoRegions();
    if (regions) script.dataset.georegions = regions;
    script.dataset.blockingmode = "manual";
    document.body.append(script);
  }, []);
  return null;
}
