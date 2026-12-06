#!/usr/bin/env python3
import os, subprocess, sys
def main():
    args = sys.argv[1:]
    build = None; filtered = []
    i = 0
    while i < len(args):
        if args[i] == '--build' and i + 1 < len(args): build = args[i+1]; i += 2
        else: filtered.append(args[i]); i += 1
    if build is None: build = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'build')
    sys.exit(subprocess.run([os.path.join(build, 'generate_cli')] + filtered).returncode)
if __name__ == '__main__': main()
