import Foundation
import Vision
import AppKit

// Apple Vision text recognition for app.generic.ocr (macOS only).
// usage: swift vision_ocr.swift img1 img2 ...  -> one JSON line per image: {"path", "texts": [{"text","conf"}]}
for path in CommandLine.arguments.dropFirst() {
    var out: [[String: Any]] = []
    if let img = NSImage(contentsOfFile: path),
       let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) {
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = .accurate
        req.usesLanguageCorrection = false
        req.minimumTextHeight = 0.0
        let h = VNImageRequestHandler(cgImage: cg, options: [:])
        try? h.perform([req])
        for obs in (req.results ?? []) {
            for c in obs.topCandidates(3) { out.append(["text": c.string, "conf": c.confidence]) }
        }
    }
    let d = try! JSONSerialization.data(withJSONObject: ["path": path, "texts": out])
    print(String(data: d, encoding: .utf8)!)
}
