/** What a page is called in front of the chip, as "Workflows in Acme". The
 *  other pages have the chip alone. */
export function getPageName(
  pathname: string,
  expertsName: string,
  isInOwnPlace: boolean,
) {
  switch (pathname) {
    case "/library":
      return "Workflows";
    case "/artifacts":
      return "Files";
    case "/experts":
      return expertsName;
    case "/teams":
      // The person's own place has none: the page says so under its own title.
      return isInOwnPlace ? null : "All teams";
    default:
      return null;
  }
}
