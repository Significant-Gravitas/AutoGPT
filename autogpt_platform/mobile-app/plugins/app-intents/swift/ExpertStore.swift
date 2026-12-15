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
    guard
      let folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first,
      let data = try? Data(contentsOf: folder.appendingPathComponent("shortcut-experts.json")),
      let records = try? JSONDecoder().decode([Record].self, from: data)
    else {
      return []
    }
    return records.map { ExpertEntity(id: $0.id, name: $0.name, role: $0.role) }
  }
}
