import { Modal } from "react-native";

import { ComputerScreen } from "./ComputerScreen";

interface Props {
  /** The owner-bound stream link; null keeps the viewer closed. */
  link: string | null;
  title: string;
  onClose: () => void;
}

/** A computer's live screen, full screen: view only until you take control. */
export function ComputerViewer({ link, title, onClose }: Props) {
  return (
    <Modal
      visible={link !== null}
      animationType="slide"
      presentationStyle="fullScreen"
      onRequestClose={onClose}
    >
      {link ? <ComputerScreen key={link} link={link} title={title} onClose={onClose} /> : null}
    </Modal>
  );
}
