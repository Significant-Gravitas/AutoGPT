import ExpoModulesCore
import Foundation

public class ShortcutExpertsModule: Module {
  public func definition() -> ModuleDefinition {
    Name("AutoGPTShortcutExperts")

    AsyncFunction("writeSnapshot") { (json: String) in
      let folder = try FileManager.default.url(
        for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: false
      )
      try Data(json.utf8).write(
        to: folder.appendingPathComponent("shortcut-experts.json"),
        options: [.atomic, .completeFileProtection]
      )
    }
  }
}
