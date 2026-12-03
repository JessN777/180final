"""Serve the built local prototype. No Python third-party packages are required."""
from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import webbrowser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=4173)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error('Use a port between 1024 and 65535.')
    root = Path(__file__).resolve().parent
    game = root / 'game'
    asset = game / 'public' / 'assets' / 'scene.ply'
    if not asset.is_file():
        raise SystemExit('Scene assets are missing. Run scripts/segment_room.py, or retrieve the assets with git lfs pull.')
    with asset.open('rb') as stream:
        if stream.read(4) != b'ply\n':
            raise SystemExit('The scene file is a Git LFS pointer. Run git lfs install, then git lfs pull from your checkout.')
    npm = shutil.which('npm.cmd' if sys.platform.startswith('win') else 'npm')
    built = game / 'dist'
    if not (built / 'index.html').is_file():
        if npm is None:
            raise SystemExit('Install Node.js, then run npm ci and npm run build inside the game directory.')
        if not (game / 'node_modules').is_dir():
            print('Installing the pinned browser dependencies...', flush=True)
            subprocess.run([npm, 'ci', '--no-audit', '--no-fund'], cwd=game, check=True)
        print('Building the prototype...', flush=True)
        subprocess.run([npm, 'run', 'build'], cwd=game, check=True)
    handler = partial(SimpleHTTPRequestHandler, directory=str(built))
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), handler)
    except OSError as error:
        raise SystemExit(f'Cannot use port {args.port}: {error}. Stop the other server or use --port 4174.')
    url = f'http://127.0.0.1:{args.port}/'
    print(f'PropHunt local prototype: {url}\nKeep this window open. Press Ctrl+C to stop.', flush=True)
    if not args.no_browser:
        threading.Timer(.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nServer stopped.')
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
