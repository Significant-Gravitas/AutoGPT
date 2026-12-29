import Foundation

/// The team as the app last fetched it. The app writes this file to its own
/// Documents folder (src/features/shortcuts/shortcutExperts.ts) with ids,
/// names and roles only, never a token, and deletes it at sign-out.
enum ExpertStore {
  private struct Record: Decodable {
    let id: String
    let name: String
    let role: String?
  }

  static func load() -> [ExpertEntity] {
    guard let folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
    else {
      return []
    }
    let url = folder.appendingPathComponent("shortcut-experts.json")
    // The app's JavaScript can't choose a protection class when it writes, so
    // the file gets complete protection here: from then on nothing reads it
    // while the phone is locked.
    try? FileManager.default.setAttributes(
      [.protectionKey: FileProtectionType.complete], ofItemAtPath: url.path)
    guard
      let data = try? Data(contentsOf: url),
      let records = try? JSONDecoder().decode([Record].self, from: data)
    else {
      return []
    }
    return records.map { ExpertEntity(id: $0.id, name: $0.name, role: $0.role) }
  }
}
