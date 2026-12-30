import type { HomeTaskIdeaGetView } from "../../types";
import { FactTable } from "../FactTable/FactTable";
import { PaneTitle } from "../PreviewPane/PreviewPaper";

interface Props {
  gets: HomeTaskIdeaGetView[];
}

/** What the customer will get from a starter, as the plan stored it: each
 *  thing by name and what it is, never a sample value. */
export function WhatYouGet({ gets }: Props) {
  return (
    <>
      <PaneTitle as="h4">What you&apos;ll get after the first run.</PaneTitle>
      <div className="mt-2.5">
        <FactTable
          variant="raised"
          facts={gets.map(({ label, detail }) => ({ label, value: detail }))}
        />
      </div>
    </>
  );
}
