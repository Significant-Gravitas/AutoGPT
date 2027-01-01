import {
  createContext,
  useContext,
  type Dispatch,
  type ReactNode,
  type SetStateAction,
} from "react";

export interface ChosenValue {
  /** Read aloud on the chip's remove button. */
  label: string;
  /** What the chip shows, if that is more than the label. */
  content?: ReactNode;
}

interface MultiSelectContextProps {
  value: string[];
  onValueChange: (value: string) => void;
  open: boolean;
  setOpen: (value: boolean) => void;
  inputValue: string;
  setInputValue: Dispatch<SetStateAction<string>>;
  activeIndex: number;
  setActiveIndex: Dispatch<SetStateAction<number>>;
  isField: boolean;
  describeValue: (value: string) => ChosenValue;
}

export const MultiSelectContext = createContext<MultiSelectContextProps | null>(
  null,
);

export function useMultiSelect() {
  const context = useContext(MultiSelectContext);
  if (!context) {
    throw new Error("useMultiSelect must be used within MultiSelectProvider");
  }
  return context;
}
