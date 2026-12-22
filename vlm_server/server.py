"""Small HTTP server around SocialNav, since the model needs a different Python version than ROS and Isaac Sim.

POST /predict   {"images": [5 base64 JPEGs, oldest first], "history": [[x, y] * 5], "goal": [x, y],
                 "num_samples": 8, "seed": optional}
             -> {"samples": [[[x, y] * 5] * num_samples], "latency_s": ...}
GET  /health -> 200 once the model is loaded
"""

import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
from model import SocialNav
from PIL import Image


class Handler(BaseHTTPRequestHandler):
    model = None

    def reply(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(200 if self.path == "/health" else 404, {})

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            images = [Image.open(io.BytesIO(base64.b64decode(im))) for im in req["images"]]
            samples, latency = self.model.predict(images, req["history"], req["goal"],
                                                  num_samples=req.get("num_samples", 1), seed=req.get("seed"))
            self.reply(200, {"samples": samples.tolist(), "latency_s": latency})
        except Exception as e:  # send any error to the client and keep serving
            self.reply(400, {"error": repr(e)})

    def log_message(self, *_):
        pass        # don't print a line for every request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18765)
    args = parser.parse_args()
    Handler.model = SocialNav()
    # the first prediction is slow, so get it out of the way
    Handler.model.predict([Image.new("RGB", (640, 480))] * 5, np.zeros((5, 2)), [0, 10])
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"listening on port {args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
