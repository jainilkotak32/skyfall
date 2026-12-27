# Skyfall on macOS 14

A port of [PycKamil/skyfall](https://github.com/PycKamil/skyfall) (MIT, upstream
commit `429295d`) that runs on macOS 14 on Apple silicon. Upstream needs
macOS 27 because it runs its model through Apple's Core AI.

Developed and measured on a MacBook with an M3 and 16 GB, macOS 14.8.3, with the
Command Line Tools 16.2 (no Xcode).

## Build and run

Needs the Command Line Tools and `cmake` (`brew install cmake`).

```sh
scripts/build_app.sh --release   # first run also builds llama.cpp and fetches the speech dylibs
open build/Skyfall.app
```

Setup then downloads the models (about 3.9 GB, plus about 520 MB for voice) into
`~/Library/Application Support/Skyfall/models` and asks for **Accessibility** and
**Screen Recording**, and **Microphone** for voice.

The app is signed ad hoc, so macOS forgets those grants after every rebuild. Run
`scripts/setup_local_codesign.sh` once to keep them: it adds a self-signed
certificate to your login keychain. (That script has not been run for this port.)

## What differs from upstream

| | Upstream | This port |
|---|---|---|
| Runtime | LiteRT-LM + Core AI, Neural Engine | llama.cpp `v1.2.0`, GPU (Metal) |
| Model | Gemma 4 E2B fine-tuned for Skyfall | Google's Gemma 4 E2B (QAT, 4-bit), not fine-tuned |
| Pointing prompt | `Point to the …` | also spells out the JSON answer form |
| Second-opinion threshold | -9 | -2, picked on the benchmark's `dev` split |
| Updates | checks GitHub | removed: it would install upstream's macOS 27 build |
| Apple SpeechAnalyzer | optional engine | removed; Parakeet and Qwen3-ASR remain |
| "Faster answers" (drafter) | on | removed |
| Liquid Glass | yes | a standard material |
| Bundle identifier | `io.github.pyckamil.skyfall` | `local.skyfall.sonoma` |

The fine-tuned model is published only as a Core AI bundle. Its model card reports
a large gap over the base model on single decisions (router 53% against 98%);
that test was not rerun here. On the whole-task benchmark below the two are level.

GPU inference is likely to use more power than the Neural Engine. That was not
measured.

## Measured here

| | This port (M3) | Upstream's record |
|---|---|---|
| `skyfall bench tasks`, 52 tasks on simulated apps | 51 pass | 51 pass (M4 Pro) |
| `skyfall bench second-opinion --split test` | 19/20 risky asked, 2/20 harmless asked | 17/20, 2/20 |
| Click decided from the accessibility tree, model warm | about 70 ms | |

The model takes about 18 s to load the first time, while Metal compiles its
shaders, and about 0.5 s after that. Finding a point on a screenshot takes about
1.3 s.

The packaged app transcribed a synthesized test clip correctly with Parakeet
(`Skyfall --real-check clip.wav`), and its windows passed `Skyfall --focus-test`.
Live microphone input, real clicks and typing
in other apps, and connecting a coding agent over MCP have **not** been tested.

## Development

```sh
scripts/swiftw.sh build --product SkyfallApp
scripts/swiftw.sh test --no-parallel
```

Use `scripts/swiftw.sh` in place of `swift`. An in-place upgrade of the Command
Line Tools can leave two stale files that stop any Swift package from building;
the script works around them without touching the system. Reinstalling the tools
fixes them for good.

Run tests with `--no-parallel`: in parallel, many time out on 8 cores, and a few
timing-sensitive ones can still fail while the Mac is busy. The
`SkyfallOnboardingTests` and `SkyfallVoiceTests` targets use XCTest, which only
Xcode has, so they were **not built or run** for this port.
