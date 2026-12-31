import type { ReactNode } from "react";

import { ForgetHireTarget } from "./hiring/ForgetHireTarget";

interface Props {
  children: ReactNode;
}

export default function MarketplaceLayout({ children }: Props) {
  return (
    <>
      <ForgetHireTarget />
      {children}
    </>
  );
}
