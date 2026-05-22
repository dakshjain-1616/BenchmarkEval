"""Entry points for autoEval: server or CLI."""

import sys
import threading
import time
import webbrowser

import uvicorn

from autoeval.cli import cli_main
from autoeval.server import app
from autoeval.settings import settings


def open_browser(url: str) -> None:
    time.sleep(1.0)
    webbrowser.open(url)


def serve_main() -> None:
    host = settings.host
    port = settings.port
    url = f"http://{host}:{port}"

    browser_thread = threading.Thread(target=open_browser, args=(url,))
    browser_thread.daemon = True
    browser_thread.start()

    print(f"Starting autoEval server at {url}")
    print("Press Ctrl+C to stop")

    uvicorn.run(app, host=host, port=port, log_level="info")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        raise SystemExit(cli_main(sys.argv[1:]))
    serve_main()


if __name__ == "__main__":
    main()
