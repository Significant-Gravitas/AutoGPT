/** What the browser's tab shows. Scripts read `document.title`, which leaves
 *  an organization's name out (`services/analytics/page-title.ts`). */
export function tabTitle() {
  return document.querySelector("title")?.textContent;
}
