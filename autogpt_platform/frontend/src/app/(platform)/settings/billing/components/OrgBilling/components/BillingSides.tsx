import type { ReactNode } from "react";

import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";

import type { BillingSide } from "../helpers";

interface Props {
  side: BillingSide;
  onSideChange: (side: string) => void;
  label: string;
  // What is under the first tab.
  children: ReactNode;
  // What is under "Your use".
  own: ReactNode;
}

export function BillingSides({
  side,
  onSideChange,
  label,
  children,
  own,
}: Props) {
  return (
    <TabsLine variant="compact" value={side} onValueChange={onSideChange}>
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
        {own}
      </TabsLineContent>
    </TabsLine>
  );
}
