import Foundation
import UIKit

/// Opens the app's prompt link: a chat with Otto or an expert, the message
/// in the composer, unsent. The app handles the link the same way whoever
/// opens it, so these actions never send anything themselves.
enum PromptLink {
  static let maxLength = 1000

  @MainActor
  static func open(expertID: String?, text: String, dictate: Bool) async {
    var components = URLComponents()
    components.scheme = "__APP_SCHEME__"
    components.host = "prompt"
    var items: [URLQueryItem] = []
    if let expertID {
      items.append(URLQueryItem(name: "expert", value: expertID))
    }
    let message = String(text.prefix(maxLength))
    if !message.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
      items.append(URLQueryItem(name: "text", value: message))
    }
    if dictate {
      items.append(URLQueryItem(name: "dictate", value: "1"))
    }
    components.queryItems = items.isEmpty ? nil : items
    // URLComponents leaves "+" alone, and the app reads a bare "+" as a space.
    components.percentEncodedQuery = components.percentEncodedQuery?
      .replacingOccurrences(of: "+", with: "%2B")
    guard let url = components.url else { return }
    _ = await UIApplication.shared.open(url)
  }
}
