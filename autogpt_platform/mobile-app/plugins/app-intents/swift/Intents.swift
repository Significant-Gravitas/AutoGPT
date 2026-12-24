import AppIntents
import Foundation

struct SendMessageIntent: AppIntent {
  static let title: LocalizedStringResource = "Send Message"
  static let description: IntentDescription? = IntentDescription(
    "Opens a chat with Otto or one of your experts with your message in it, ready to send."
  )
  static let openAppWhenRun = true
  // Its parameters list your team, so never on a locked phone.
  static let authenticationPolicy: IntentAuthenticationPolicy = .requiresLocalDeviceAuthentication

  @Parameter(title: "To", requestValueDialog: "Who is it for?")
  var expert: ExpertEntity

  @Parameter(title: "Message", requestValueDialog: "What's the message?")
  var message: String

  static var parameterSummary: some ParameterSummary {
    Summary("Send \(\.$message) to \(\.$expert)")
  }

  @MainActor
  func perform() async throws -> some IntentResult {
    try await PromptLink.open(expertID: expert.id, text: message, dictate: false)
    return .result()
  }
}

struct StartDictationIntent: AppIntent {
  static let title: LocalizedStringResource = "Start Dictation"
  static let description: IntentDescription? = IntentDescription(
    "Opens a chat and starts listening. With no one picked, the chat is with Otto."
  )
  static let openAppWhenRun = true
  // Its parameters list your team, so never on a locked phone.
  static let authenticationPolicy: IntentAuthenticationPolicy = .requiresLocalDeviceAuthentication

  @Parameter(title: "To")
  var expert: ExpertEntity?

  static var parameterSummary: some ParameterSummary {
    Summary("Start dictation to \(\.$expert)")
  }

  @MainActor
  func perform() async throws -> some IntentResult {
    try await PromptLink.open(expertID: expert?.id, text: "", dictate: true)
    return .result()
  }
}

struct ListExpertsIntent: AppIntent {
  static let title: LocalizedStringResource = "List Experts"
  static let description: IntentDescription? = IntentDescription(
    "Lists the experts on your team, to pick one for Send Message."
  )
  // Names and roles are not for a locked phone.
  static let authenticationPolicy: IntentAuthenticationPolicy = .requiresLocalDeviceAuthentication

  func perform() async throws -> some IntentResult & ReturnsValue<[ExpertEntity]> & ProvidesDialog {
    let experts = ExpertStore.load()
    guard !experts.isEmpty else {
      return .result(value: [], dialog: "No experts yet. Open AutoGPT to load your team.")
    }
    let names = ListFormatter.localizedString(byJoining: experts.map(\.name))
    return .result(value: experts, dialog: "Your team: \(names)")
  }
}

struct AutoGPTShortcuts: AppShortcutsProvider {
  static var appShortcuts: [AppShortcut] {
    AppShortcut(
      intent: SendMessageIntent(),
      phrases: [
        "Send a message with \(.applicationName)",
        "Message my team in \(.applicationName)",
      ],
      shortTitle: "Send Message",
      systemImageName: "paperplane"
    )
    AppShortcut(
      intent: StartDictationIntent(),
      phrases: [
        "Dictate to \(.applicationName)",
        "Start dictation in \(.applicationName)",
      ],
      shortTitle: "Start Dictation",
      systemImageName: "mic"
    )
    AppShortcut(
      intent: ListExpertsIntent(),
      phrases: [
        "List my experts in \(.applicationName)",
        "Who is on my team in \(.applicationName)",
      ],
      shortTitle: "List Experts",
      systemImageName: "person.3"
    )
  }
}
