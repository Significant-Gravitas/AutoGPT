/** What the browser's tab shows. `document.title` leaves out the names people
 *  gave, an organization's or a workflow's (`services/analytics/page-title.ts`). */
export function tabTitle() {
  return document.querySelector("title")?.textContent;
}
