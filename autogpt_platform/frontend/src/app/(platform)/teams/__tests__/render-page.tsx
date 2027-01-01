import type { QueryClient } from "@tanstack/react-query";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactElement } from "react";

import { render } from "@/tests/integrations/test-utils";

interface Options {
  /** The address it opens at, from its "?" on. */
  search?: string;
  queryClient?: QueryClient;
}

/**
 * Opens a page whose address remembers, as a browser's does. The tests' usual
 * one always answers with the first address: a render that comes between a
 * click on a tab and the address being written then goes back to the first tab.
 */
export function renderPage(
  page: ReactElement,
  { search = "", queryClient }: Options = {},
) {
  return render(
    <NuqsTestingAdapter searchParams={search} hasMemory>
      {page}
    </NuqsTestingAdapter>,
    { queryClient },
  );
}
