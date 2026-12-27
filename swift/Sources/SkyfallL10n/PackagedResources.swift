import Foundation

extension Bundle {
    /// This target's resources. SwiftPM 6.0's `Bundle.module` looks beside the
    /// app rather than in Contents/Resources, and then falls back to the build
    /// folder: a packaged app would stop launching once that folder is gone.
    static let l10nResources: Bundle = {
        let packaged = Bundle.main.resourceURL?.appendingPathComponent("skyfall_SkyfallL10n.bundle")
        return packaged.flatMap { Bundle(url: $0) } ?? .module
    }()
}
