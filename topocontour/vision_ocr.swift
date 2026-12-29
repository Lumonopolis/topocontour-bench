import Foundation
import CoreGraphics
import ImageIO
import Vision

struct TokenBox: Codable {
    let text: String
    let conf: Float
    let quad: [[Double]] // [[x,y], ...] in top-left pixel coordinates of original image
    let angle: Int
}

func loadCGImage(_ path: String) -> CGImage? {
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
    return CGImageSourceCreateImageAtIndex(src, 0, nil)
}

func recognizeAtAngle(orig: CGImage, angleDeg: Int) -> [TokenBox] {
    let origW = Double(orig.width)
    let origH = Double(orig.height)
    let rad = Double(angleDeg) * Double.pi / 180.0
    let cosA = cos(rad)
    let sinA = sin(rad)

    let targetImg: CGImage
    let canvasW: Double
    let canvasH: Double
    if angleDeg == 0 {
        targetImg = orig
        canvasW = origW
        canvasH = origH
    } else {
        let diag = Int(ceil(hypot(origW, origH)))
        canvasW = Double(diag)
        canvasH = Double(diag)
        guard let cs = orig.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(
                  data: nil,
                  width: diag,
                  height: diag,
                  bitsPerComponent: 8,
                  bytesPerRow: 0,
                  space: cs,
                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
              )
        else { return [] }
        ctx.setFillColor(CGColor(red: 0.96, green: 0.96, blue: 0.93, alpha: 1.0))
        ctx.fill(CGRect(x: 0, y: 0, width: diag, height: diag))
        // CoreGraphics Y-up coords: rotate by +rad CCW around canvas center
        ctx.translateBy(x: canvasW / 2.0, y: canvasH / 2.0)
        ctx.rotate(by: rad)
        ctx.translateBy(x: -origW / 2.0, y: -origH / 2.0)
        ctx.draw(orig, in: CGRect(x: 0, y: 0, width: origW, height: origH))
        guard let made = ctx.makeImage() else { return [] }
        targetImg = made
    }

    var out: [TokenBox] = []
    let req = VNRecognizeTextRequest { request, _ in
        guard let obsList = request.results as? [VNRecognizedTextObservation] else { return }
        for obs in obsList {
            guard let top = obs.topCandidates(1).first else { continue }
            let fullStr = top.string
            let conf = top.confidence
            var idx = fullStr.startIndex
            while idx < fullStr.endIndex {
                while idx < fullStr.endIndex && fullStr[idx].isWhitespace {
                    idx = fullStr.index(after: idx)
                }
                if idx >= fullStr.endIndex { break }
                var end = idx
                while end < fullStr.endIndex && !fullStr[end].isWhitespace {
                    end = fullStr.index(after: end)
                }
                let word = String(fullStr[idx..<end])
                if let rectObs = try? top.boundingBox(for: idx..<end) {
                    let pts: [CGPoint] = [rectObs.topLeft, rectObs.topRight, rectObs.bottomRight, rectObs.bottomLeft]
                    // Vision normalized coords are in Y-up space matching CGContext!
                    // Forward transform: (cx, cy) = R(+rad) * (ox - origW/2, oy_up - origH/2) + (canvasW/2, canvasH/2)
                    // Inverse transform: (dx, dy) = R(-rad) * (cx - canvasW/2, cy - canvasH/2)
                    let mapped: [[Double]] = pts.map { p in
                        let cx = Double(p.x) * canvasW
                        let cy = Double(p.y) * canvasH
                        let ox: Double
                        let oyTop: Double
                        if angleDeg == 0 {
                            ox = cx
                            oyTop = origH - cy
                        } else {
                            let rx = cx - canvasW / 2.0
                            let ry = cy - canvasH / 2.0
                            let dx = cosA * rx + sinA * ry
                            let dy = -sinA * rx + cosA * ry
                            ox = min(max(dx + origW / 2.0, 0.0), origW)
                            let oyUp = dy + origH / 2.0
                            oyTop = min(max(origH - oyUp, 0.0), origH)
                        }
                        return [round(ox * 10.0) / 10.0, round(oyTop * 10.0) / 10.0]
                    }
                    out.append(TokenBox(text: word, conf: conf, quad: mapped, angle: angleDeg))
                }
                idx = end
            }
        }
    }
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = false
    req.usesCPUOnly = true
    req.minimumTextHeight = 0.007
    let handler = VNImageRequestHandler(cgImage: targetImg, orientation: .up, options: [:])
    try? handler.perform([req])
    return out
}

let args = Array(CommandLine.arguments.dropFirst())
var multiAngle = false
var paths: [String] = []
for a in args {
    if a == "--multi-angle" {
        multiAngle = true
    } else {
        paths.append(a)
    }
}

let angles = multiAngle ? [0, 90, 270, 45, 315] : [0]
var results: [String: [TokenBox]] = [:]
for p in paths {
    guard let img = loadCGImage(p) else {
        results[p] = []
        continue
    }
    var boxes: [TokenBox] = []
    for ang in angles {
        boxes.append(contentsOf: recognizeAtAngle(orig: img, angleDeg: ang))
    }
    results[p] = boxes
}

let encoder = JSONEncoder()
if let data = try? encoder.encode(results), let s = String(data: data, encoding: .utf8) {
    print(s)
}
