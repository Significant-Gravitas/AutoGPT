import CryptoKit
import Foundation
import UIKit

// The widget extension can't load a picture from the web, so the app saves a
// small copy of the expert's picture in the app group for it to read.
enum AvatarStore {
  private static let side: CGFloat = 96

  static func folder() -> URL? {
    FileManager.default
      .containerURL(forSecurityApplicationGroupIdentifier: TaskActivityAttributes.appGroup)?
      .appendingPathComponent(TaskActivityAttributes.avatarFolder, isDirectory: true)
  }

  /// The file a picture is saved under, whether or not it is saved yet; nil
  /// when there is no picture to show. The widget draws the initial until
  /// the file is there.
  static func fileName(_ address: String?) -> String? {
    guard
      let address,
      let url = URL(string: address),
      let scheme = url.scheme?.lowercased(),
      scheme == "https" || scheme == "http"
    else { return nil }
    let digest = SHA256.hash(data: Data(address.utf8))
    return digest.prefix(16).map { String(format: "%02x", $0) }.joined() + ".png"
  }

  /// Downloads the picture into `fileName(address)` unless it is there already.
  static func save(_ address: String?) async {
    guard
      let address,
      let url = URL(string: address),
      let name = fileName(address),
      let folder = folder()
    else { return }
    let file = folder.appendingPathComponent(name)
    if FileManager.default.fileExists(atPath: file.path) { return }
    let request = URLRequest(url: url, cachePolicy: .returnCacheDataElseLoad, timeoutInterval: 4)
    guard
      let (data, response) = try? await URLSession.shared.data(for: request),
      (response as? HTTPURLResponse)?.statusCode == 200,
      let image = UIImage(data: data),
      let png = shrink(image).pngData()
    else { return }
    try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    try? png.write(to: file, options: .atomic)
  }

  static func clear() {
    guard let folder = folder() else { return }
    try? FileManager.default.removeItem(at: folder)
  }

  /// Fills a small square, cropping the longer side.
  private static func shrink(_ image: UIImage) -> UIImage {
    let format = UIGraphicsImageRendererFormat()
    format.scale = 1
    let scale = max(side / image.size.width, side / image.size.height)
    let drawn = CGSize(width: image.size.width * scale, height: image.size.height * scale)
    return UIGraphicsImageRenderer(size: CGSize(width: side, height: side), format: format)
      .image { _ in
        image.draw(
          in: CGRect(
            x: (side - drawn.width) / 2,
            y: (side - drawn.height) / 2,
            width: drawn.width,
            height: drawn.height
          )
        )
      }
  }
}
