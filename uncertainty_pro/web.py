"""Local-only browser interface. No external service, accounts, or persistence."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import webbrowser

from .expressions import _parse_corr, _parse_vars, monte_carlo, propagate
from .project import format_result

MAX_BODY = 16_384
MAX_WEB_SAMPLES = 5_000

PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Uncertainty Pro</title><style>
:root{font:16px/1.5 system-ui,sans-serif;color:#152736;background:#f2f6f8}body{margin:0}main{max-width:850px;margin:2rem auto;padding:0 1rem}
h1{font-size:2.1rem;margin-bottom:.2rem}section{background:white;border:1px solid #d5e0e5;border-radius:12px;padding:1.3rem;margin:1rem 0}
label{display:block;font-weight:650;margin:.8rem 0 .2rem}input,textarea{font:inherit;box-sizing:border-box;width:100%;border:1px solid #8197a2;border-radius:6px;padding:.6rem}
textarea{resize:vertical}button{font:inherit;border:0;border-radius:6px;padding:.65rem 1rem;background:#125b79;color:white;cursor:pointer}
button:hover{background:#0a435c}small,.hint{color:#526772}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:.95rem}a{color:#125b79}
.warning{border-left:4px solid #c48423}code{background:#edf3f5;padding:.1rem .25rem}
</style></head><body><main>
<h1>Uncertainty Pro</h1><p>Explore how uncertainties affect a calculation.</p>
<section class="warning"><strong>Educational tool.</strong> The default result is a first-order approximation, not a confidence interval. Enter standard uncertainties, not arbitrary error bounds. Results are not validated for clinical or safety-critical use.</section>
<section><form id="form">
<label for="expression">Expression</label><input id="expression" value="x*y" required spellcheck="false">
<p class="hint">Use <code>+</code>, <code>-</code>, <code>*</code>, <code>/</code>, <code>**</code>, <code>sqrt</code>, <code>sin</code>, <code>cos</code>, <code>tan</code>, <code>log</code>, <code>exp</code>, <code>pi</code> and <code>e</code>. Angles are in radians.</p>
<label for="variables">Measurements, one per line</label><textarea id="variables" rows="4" required spellcheck="false">x=10.5+/-0.2
y=2.0+/-0.1</textarea><small>Format: name = value +/- standard uncertainty. Reusing a name means reusing the same measurement.</small>
<label for="correlations">Correlations (optional, one per line)</label><textarea id="correlations" rows="2" placeholder="x,y=0.5" spellcheck="false"></textarea><small>Unspecified correlations are assumed zero. Simulation does not support correlations.</small>
<label for="samples">Independent normal simulation (optional number of draws)</label><input id="samples" type="number" min="100" max="5000" step="1" placeholder="Leave blank for first-order only"><small>100–5,000 draws. Assumes independent normal inputs. Any invalid draw stops the calculation; none are silently discarded.</small>
<label for="seed">Simulation seed</label><input id="seed" type="number" value="0" step="1">
<p><button type="submit">Calculate</button></p></form></section>
<section aria-live="polite"><h2>Results</h2><pre id="output">Enter a calculation above.</pre></section>
<p class="hint">Calculations stay on this computer while the local server is running. No history or account is stored by the app.</p>
<script>
const form=document.getElementById('form'), output=document.getElementById('output');
const lines=id=>document.getElementById(id).value.split('\n').map(x=>x.trim()).filter(Boolean);
form.addEventListener('submit',async event=>{event.preventDefault();output.textContent='Calculating…';
const samples=document.getElementById('samples').value, seed=document.getElementById('seed').value;
try{const response=await fetch('/calculate',{method:'POST',headers:{'Content-Type':'application/json','X-Local-Token':'__TOKEN__'},
body:JSON.stringify({expression:document.getElementById('expression').value,variables:lines('variables'),correlations:lines('correlations'),samples:samples?Number(samples):null,seed:Number(seed)})});
const data=await response.json();if(!response.ok)throw new Error(data.error||'Calculation failed');
let text=`Nominal value: ${data.value}\nStandard uncertainty: ${data.standard_uncertainty}\nFormatted: ${data.formatted}\n\nDerivatives: ${JSON.stringify(data.gradient)}\nVariance terms: ${JSON.stringify(data.variance_contributions)}\nCovariance terms: ${JSON.stringify(data.covariance_contributions)}`;
if(data.warnings.length)text+='\n\nWarning: '+data.warnings.join('\nWarning: ');
if(data.monte_carlo){const m=data.monte_carlo;text+=`\n\nIndependent normal simulation (${m.samples} draws; seed ${m.seed})\nMean: ${m.mean}\nSample standard deviation: ${m.standard_deviation}\nEmpirical 95% equal-tail interval: ${m.interval_95_equal_tail.join(' to ')}\nThe result depends on the distribution assumption and has sampling error.`;}
output.textContent=text;}catch(err){output.textContent='Error: '+err.message;}});
</script></main></body></html>'''


def make_handler(token: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Avoid writing users' calculations and request paths to a log.
            pass

        def _send(self, status, content, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(content)

        def _json(self, status, obj):
            self._send(status, json.dumps(obj, allow_nan=False).encode(), "application/json; charset=utf-8")

        def _host_ok(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            if not self._host_ok() or self.path != "/":
                self.send_error(404)
                return
            self._send(200, PAGE.replace("__TOKEN__", token).encode(), "text/html; charset=utf-8")

        def do_POST(self):
            origin = f"http://127.0.0.1:{self.server.server_port}"
            if (self.path != "/calculate" or not self._host_ok() or
                self.headers.get("Origin") != origin or
                not secrets.compare_digest(self.headers.get("X-Local-Token", ""), token)):
                self._json(403, {"error": "Request not authorized"})
                return
            try:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected JSON")
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= MAX_BODY:
                    raise ValueError("Request is empty or too large")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object")
                expr, var_items, corr_items = payload.get("expression"), payload.get("variables"), payload.get("correlations", [])
                if not isinstance(expr, str) or not isinstance(var_items, list) or not isinstance(corr_items, list):
                    raise ValueError("Enter an expression, measurements and optional correlations")
                if not all(isinstance(v, str) for v in var_items + corr_items):
                    raise ValueError("Measurements and correlations must be text")
                variables, correlations = _parse_vars(var_items), _parse_corr(corr_items)
                result = propagate(expr, variables, correlations)
                result["formatted"] = format_result(result["value"], result["standard_uncertainty"])
                samples = payload.get("samples")
                if samples is not None:
                    if correlations:
                        raise ValueError("Simulation supports independent inputs only")
                    if type(samples) is not int or not 100 <= samples <= MAX_WEB_SAMPLES:
                        raise ValueError(f"Simulation needs 100 to {MAX_WEB_SAMPLES} draws")
                    result["monte_carlo"] = monte_carlo(expr, variables, samples=samples, seed=payload.get("seed", 0))
                self._json(200, result)
            except (ValueError, OverflowError, TypeError, UnicodeError) as exc:
                self._json(400, {"error": str(exc)})

    return Handler


def main():
    token = secrets.token_hex(32)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(token))
    server.daemon_threads = True
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Uncertainty Pro is available at {url}\nPress Ctrl+C to stop.", flush=True)
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
