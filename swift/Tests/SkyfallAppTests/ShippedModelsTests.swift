import Foundation
import SkyfallCore
import Testing

@testable import SkyfallOnboarding

@Suite struct ShippedModelsTests {
    @Test("Setup downloads exactly the language model files the engine opens")
    func languageModelFiles() throws {
        let repository = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
        let lock = try ModelsLock.load(url: repository.appendingPathComponent("config/models.lock"))
        #expect(lock.model.map(\.dest) == [MODEL_FILENAME, PROJECTOR_FILENAME])
    }
}
