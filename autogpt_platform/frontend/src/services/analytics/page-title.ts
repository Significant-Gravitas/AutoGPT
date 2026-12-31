import type { BeforeSendFn } from "posthog-js";

export const SITE_TITLE = "AutoGPT Platform";

/** On a `<title>` that names somebody's organization: the same title without
 *  it, for the tools that report page views. */
export const PLAIN_TITLE_ATTRIBUTE = "data-plain-title";

/** The tab's title as analytics may have it, without an organization's name. */
export function getPlainPageTitle() {
  const title = document.head.querySelector("title");
  return (
    title?.getAttribute(PLAIN_TITLE_ATTRIBUTE) || document.title || SITE_TITLE
  );
}

/** PostHog `before_send` hook: posthog-js puts the tab's title on every page
 *  view. */
export const reportPlainPageTitle: BeforeSendFn = (event) => {
  if (!event || event.event !== "$pageview") return event;
  return {
    ...event,
    properties: { ...event.properties, title: getPlainPageTitle() },
  };
};
