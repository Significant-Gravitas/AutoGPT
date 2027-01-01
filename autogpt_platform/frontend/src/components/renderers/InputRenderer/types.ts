import { BlockUIType } from "@/lib/autogpt-server-api/types";
import { FormContextType } from "@rjsf/utils";

export interface ExtendedFormContextType extends FormContextType {
  nodeId?: string;
  uiType?: BlockUIType;
  showHandles?: boolean;
  size?: "small" | "medium" | "large";
  showOptionalToggle?: boolean;
  organizationId?: string | null;
  teamId?: string | null;
  // Why files and accounts can't be added now, or null.
  workOffReason?: string | null;
  domIdPrefix?: string;
}

export type PathSegment = {
  key: string;
  type: "property" | "item" | "additional" | "normal";
  index?: number;
};
