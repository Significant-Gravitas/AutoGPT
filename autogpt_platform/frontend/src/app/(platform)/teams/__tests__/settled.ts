import type { QueryClient } from "@tanstack/react-query";
import { expect } from "vitest";

import { waitFor } from "@/tests/integrations/test-utils";

/** Waits until the page has every answer it asked for, before a test says that
 *  something isn't there: what the person may do is read apart from the teams. */
export async function settled(queryClient: QueryClient) {
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
}
