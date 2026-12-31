// Orval writes a Date into the address with String(), which the server can't
// read, so the ISO text goes in its place.
export function asQueryDate(date: Date | undefined) {
  return date?.toISOString() as unknown as Date | undefined;
}
