const ORGANIZATION_PAGES = ["/teams", "/settings/organization"];

/** Whether the page is about an organization and shows nothing of the person's
 *  own place. */
export function isOrganizationPage(pathname: string) {
  return ORGANIZATION_PAGES.some(
    (page) => pathname === page || pathname.startsWith(`${page}/`),
  );
}
