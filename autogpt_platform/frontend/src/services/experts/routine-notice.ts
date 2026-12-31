/** What the server says to whoever becomes responsible for a routine, one
 *  sentence at a time. It is one text, with names and addresses in it that have
 *  points of their own, so it is cut only where a next sentence of it begins. */
export function splitNotice(notice: string) {
  return notice
    .split(/(?<=\.)\s+(?=(?:It|Before|After|An|Its) )/)
    .filter((sentence) => sentence.trim() !== "");
}
