interface Page<T> {
  rows: T[];
  total: number;
}

interface Args<T> {
  pageSize: number;
  getID: (row: T) => string;
  loadPage: (page: number) => Promise<Page<T>>;
}

/** Every row of a list that the server gives in pages, and whether that is
 * all of them. */
export async function loadWhole<T>(args: Args<T>) {
  const loaded = await loadPages(args);
  // One that left the list meanwhile moved another onto a page read before.
  return loaded.isWhole ? loaded : loadPages(args);
}

async function loadPages<T>({ pageSize, getID, loadPage }: Args<T>) {
  // By id: one that is added meanwhile moves the last of a page onto the next.
  const found = new Map<string, T>();
  const totals = new Set<number>();
  for (let page = 1; ; page += 1) {
    const { rows, total } = await loadPage(page);
    totals.add(total);
    rows.forEach((row) => found.set(getID(row), row));
    if (rows.length === 0 || page * pageSize >= total) {
      return {
        rows: [...found.values()],
        isWhole: totals.size === 1 && totals.has(found.size),
      };
    }
  }
}
