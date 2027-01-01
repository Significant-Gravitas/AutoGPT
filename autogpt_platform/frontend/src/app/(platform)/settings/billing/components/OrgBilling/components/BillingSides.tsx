import type { ReactNode } from "react";

import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";

import type { useOrgBilling } from "../useOrgBilling";
import { OwnSide } from "./OwnSide";

interface Props {
  billing: ReturnType<typeof useOrgBilling>;
  label: string;
  // What is under the first tab.
  children: ReactNode;
}

export function BillingSides({ billing, label, children }: Props) {
  return (
    <TabsLine
      variant="compact"
      value={billing.side}
      onValueChange={billing.setSide}
    >
      <div className="w-full sm:w-80">
        <TabsLineList>
          <TabsLineTrigger value="org">{label}</TabsLineTrigger>
          <TabsLineTrigger value="you">Your use</TabsLineTrigger>
        </TabsLineList>
      </div>
      <TabsLineContent value="org" className="mt-5">
        {children}
      </TabsLineContent>
      <TabsLineContent value="you" className="mt-5">
        <OwnSide billing={billing} />
      </TabsLineContent>
    </TabsLine>
  );
}
