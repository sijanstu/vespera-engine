import UIKit
import WebKit
import AVFoundation

final class GameViewController: UIViewController, WKNavigationDelegate, WKUIDelegate, WKScriptMessageHandler {
    private var webView: WKWebView!
    private let schemeHandler = WebSchemeHandler()

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = UIColor(red: 0.03, green: 0.03, blue: 0.03, alpha: 1)
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .default, options: [])
        try? AVAudioSession.sharedInstance().setActive(true)

        let config = WKWebViewConfiguration()
        config.setURLSchemeHandler(schemeHandler, forURLScheme: "app")
        config.allowsInlineMediaPlayback = true
        config.mediaTypesRequiringUserActionForPlayback = []
        config.preferences.javaScriptCanOpenWindowsAutomatically = false
        config.websiteDataStore = .default()
        config.userContentController.add(self, name: "log")
        let hook = """
        (function(){
          const send = (lvl, args) => {
            try { window.webkit.messageHandlers.log.postMessage(lvl + ': ' + Array.prototype.map.call(args, a => { try { return typeof a === 'object' ? JSON.stringify(a) : String(a); } catch(e){ return String(a); } }).join(' ')); } catch(e){}
          };
          const ol = console.log, ow = console.warn, oe = console.error;
          console.log = function(){ send('LOG', arguments); ol.apply(console, arguments); };
          console.warn = function(){ send('WARN', arguments); ow.apply(console, arguments); };
          console.error = function(){ send('ERR', arguments); oe.apply(console, arguments); };
          window.addEventListener('error', (e) => send('WINDOW', [e.message, e.filename, e.lineno]));
          window.addEventListener('unhandledrejection', (e) => send('REJECT', [String(e.reason)]));
        })();
        """
        config.userContentController.addUserScript(WKUserScript(source: hook, injectionTime: .atDocumentStart, forMainFrameOnly: true))

        webView = WKWebView(frame: view.bounds, configuration: config)
        webView.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        webView.navigationDelegate = self
        webView.uiDelegate = self
        webView.allowsBackForwardNavigationGestures = false
        webView.allowsLinkPreview = false
        webView.scrollView.isScrollEnabled = false
        webView.scrollView.bounces = false
        webView.scrollView.contentInsetAdjustmentBehavior = .never
        webView.isOpaque = false
        webView.backgroundColor = .black
        view.addSubview(webView)

        if let url = URL(string: "app://local/play.html") {
            webView.load(URLRequest(url: url))
        }
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        NSLog("VESPERA_JS %@", String(describing: message.body))
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        let auto = ProcessInfo.processInfo.arguments.contains("--autostart")
        DispatchQueue.main.asyncAfter(deadline: .now() + (auto ? 2.5 : 5.0)) { [weak self] in
            guard let self = self else { return }
            if auto {
                self.webView.evaluateJavaScript("document.getElementById('playBtn') && document.getElementById('playBtn').click();")
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + (auto ? 2.2 : 0.0)) { [weak self] in
                self?.webView.evaluateJavaScript("(function(){ try { const m = window.VESPERA && VESPERA.models ? VESPERA.models() : null; const g = window.VESPERA && VESPERA.game ? VESPERA.game() : null; const c = document.getElementById('gl'); return JSON.stringify({ models: document.body.dataset.models, hasVespera: !!window.VESPERA, loaded: m && m.loaded, rows: m && m.rows ? m.rows.length : 0, modelRows: m && m.rows ? m.rows.map(r => r.model + ':' + r.clip + ':' + (r.player ? 'P' : 'E')) : [], files: m && m.files ? m.files.length : 0, clips: m && m.clips ? m.clips.length : 0, enemyAlive: g ? g.state[12] : -1, enemyPos: g && g.enemies ? g.enemies.slice(0, 3).map(v => Math.round(v * 10) / 10) : [], glErr: c && c.getContext('webgl2') ? c.getContext('webgl2').getError() : -9, mode: document.body.dataset.mode, txt: document.getElementById('loadingText').textContent }); } catch(e){ return 'diagfail ' + e; } })()") { res, err in
                    NSLog("VESPERA_DIAG %@ %@", String(describing: res), String(describing: err))
                }
            }
        }
    }

    override var prefersStatusBarHidden: Bool { true }
    override var prefersHomeIndicatorAutoHidden: Bool { true }
    override var supportedInterfaceOrientations: UIInterfaceOrientationMask { .landscape }
    override var preferredInterfaceOrientationForPresentation: UIInterfaceOrientation { .landscapeRight }

    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url = navigationAction.request.url else { decisionHandler(.cancel); return }
        if url.scheme == "app" {
            let path = url.path
            if path == "/index.html" || path == "/" || path.hasPrefix("/guides") || path == "/changelog.html" {
                UIApplication.shared.open(URL(string: "https://vespera.sijanbhandari.com.np/")!)
                decisionHandler(.cancel)
                return
            }
            decisionHandler(.allow)
            return
        }
        if url.scheme == "http" || url.scheme == "https" {
            UIApplication.shared.open(url)
            decisionHandler(.cancel)
            return
        }
        decisionHandler(.allow)
    }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration, for navigationAction: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let url = navigationAction.request.url { UIApplication.shared.open(url) }
        return nil
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        webView.reload()
    }
}

final class WebSchemeHandler: NSObject, WKURLSchemeHandler {
    private let root: URL = {
        let base = Bundle.main.resourceURL ?? Bundle.main.bundleURL
        return base.appendingPathComponent("web", isDirectory: true)
    }()

    func webView(_ webView: WKWebView, start urlSchemeTask: WKURLSchemeTask) {
        guard let url = urlSchemeTask.request.url else { return }
        var rel = url.path.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        if rel.isEmpty { rel = "play.html" }
        // Reject traversal and serve only files inside the bundled web folder.
        guard !rel.contains(".."), rel.range(of: "^[A-Za-z0-9._/-]+$", options: .regularExpression) != nil else {
            fail(urlSchemeTask, code: 404); return
        }
        let fileURL = root.appendingPathComponent(rel)
        guard let data = try? Data(contentsOf: fileURL) else { fail(urlSchemeTask, code: 404); return }
        let mime = Self.mime(for: fileURL.pathExtension.lowercased())
        // A real HTTP 200 response keeps fetch() happy (res.ok, res.status, arrayBuffer/json parsing).
        let headers = ["Content-Type": mime, "Content-Length": String(data.count), "Cache-Control": "no-store"]
        let response = HTTPURLResponse(url: url, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: headers)
            ?? URLResponse(url: url, mimeType: mime, expectedContentLength: data.count, textEncodingName: nil)
        urlSchemeTask.didReceive(response)
        urlSchemeTask.didReceive(data)
        urlSchemeTask.didFinish()
    }

    func webView(_ webView: WKWebView, stop urlSchemeTask: WKURLSchemeTask) {}

    private func fail(_ task: WKURLSchemeTask, code: Int) {
        if let url = task.request.url {
            let resp = HTTPURLResponse(url: url, statusCode: code, httpVersion: nil, headerFields: nil)!
            task.didReceive(resp)
        }
        task.didFinish()
    }

    private static func mime(for ext: String) -> String {
        switch ext {
        case "html": return "text/html"
        case "js", "mjs": return "text/javascript"
        case "wasm": return "application/wasm"
        case "json": return "application/json"
        case "css": return "text/css"
        case "svg": return "image/svg+xml"
        case "png": return "image/png"
        case "jpg", "jpeg": return "image/jpeg"
        case "webp": return "image/webp"
        case "woff2": return "font/woff2"
        case "txt": return "text/plain"
        case "glb": return "model/gltf-binary"
        default: return "application/octet-stream"
        }
    }
}
