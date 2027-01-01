import Foundation

/// What the app last loaded for Home: titles, kinds and where a tap goes in
/// the app. The app writes it (src/features/homeWidget/widgetStore.ts) and
/// removes it at sign-out. Read as data only: links are built here, from the
/// app's own routes.
struct HomeWidgetSnapshot: Decodable {
  struct Item: Decodable, Identifiable {
    let id: String
    let kind: String
    let title: String
    let detail: String
    /// `chat/<session id>`, `team`, or "" for the app's Home.
    let target: String
  }

  let version: Int
  let updatedAt: Double
  let askToken: String?
  let items: [Item]

  static let appGroup = "group.co.agpt.autogpt.app"
  static let key = "home-widget-snapshot"
  static let maxItems = 3

  var updated: Date { Date(timeIntervalSince1970: updatedAt / 1000) }

  /// Nil when nobody is signed in, or the app hasn't loaded Home yet.
  static func load() -> HomeWidgetSnapshot? {
    guard
      let json = UserDefaults(suiteName: appGroup)?.string(forKey: key),
      let snapshot = try? JSONDecoder().decode(HomeWidgetSnapshot.self, from: Data(json.utf8)),
      snapshot.version == 1
    else {
      return nil
    }
    return snapshot
  }

  /// For the widget gallery, so nobody's real work shows there.
  static let preview = HomeWidgetSnapshot(
    version: 1,
    updatedAt: Date().timeIntervalSince1970 * 1000,
    askToken: nil,
    items: [
      Item(id: "1", kind: "approval", title: "Send the weekly report", detail: "Mina · Needs you", target: ""),
      Item(id: "2", kind: "running", title: "Follow up with new leads", detail: "Leo · Working now", target: ""),
    ]
  )
}

/// Links into the app, only to its own routes.
enum HomeWidgetLink {
  private static let scheme = "autogpt-app"
  private static let chatTarget = #"^chat/[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$"#
  private static let passPattern = #"^[A-Za-z0-9-]{1,64}$"#

  /// An empty chat with Otto. With the app's pass it starts listening; without
  /// one the app opens the composer and waits for a tap on the microphone.
  static func askOtto(token: String?) -> URL {
    var components = URLComponents()
    components.scheme = scheme
    components.host = "prompt"
    if let token, token.range(of: passPattern, options: .regularExpression) != nil {
      components.queryItems = [
        URLQueryItem(name: "dictate", value: "1"),
        URLQueryItem(name: "dictationToken", value: token),
      ]
    }
    return components.url ?? URL(string: "\(scheme)://prompt")!
  }

  /// The app's Home.
  static let home = URL(string: "\(scheme)://")!

  /// The chat or the team page an item opens, or nil for the app's Home.
  static func item(_ target: String) -> URL? {
    if target == "team" { return URL(string: "\(scheme)://team") }
    guard target.range(of: chatTarget, options: .regularExpression) != nil else { return nil }
    return URL(string: "\(scheme)://\(target)")
  }
}
