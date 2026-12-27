import AppIntents
import Foundation

/// Otto or one of your experts, as Shortcuts and Siri offer them.
struct ExpertEntity: AppEntity {
  static let typeDisplayRepresentation: TypeDisplayRepresentation = "Expert"
  static let defaultQuery = ExpertQuery()

  /// The app's prompt link reads this id as Otto.
  static let otto = ExpertEntity(id: "otto", name: "Otto", role: "Head of AI")

  let id: String
  let name: String
  let role: String?

  var displayRepresentation: DisplayRepresentation {
    guard let role, !role.isEmpty else {
      return DisplayRepresentation(title: "\(name)")
    }
    return DisplayRepresentation(title: "\(name)", subtitle: "\(role)")
  }

  /// Otto first, then the team the app last saw.
  static func everyone() -> [ExpertEntity] {
    [otto] + ExpertStore.load()
  }
}

struct ExpertQuery: EntityStringQuery {
  func entities(for identifiers: [ExpertEntity.ID]) async throws -> [ExpertEntity] {
    let known = ExpertEntity.everyone()
    return identifiers.compactMap { id in known.first { $0.id == id } }
  }

  func entities(matching string: String) async throws -> [ExpertEntity] {
    ExpertEntity.everyone().filter { $0.name.localizedCaseInsensitiveContains(string) }
  }

  func suggestedEntities() async throws -> [ExpertEntity] {
    ExpertEntity.everyone()
  }
}
