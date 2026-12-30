/** What a page is called in front of the chip, as "Workflows in Acme". The
 *  other pages have the chip alone. */
export function getPageName(pathname: string, expertsName: string) {
  switch (pathname) {
    case "/library":
      return "Workflows";
    case "/artifacts":
      return "Files";
    case "/experts":
      return expertsName;
    case "/teams":
      return "All teams";
    default:
      return null;
  }
}
