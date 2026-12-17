#!/usr/bin/env bash
set -e

if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
    echo "Node.js 20 or newer and npm are required." >&2
    exit 1
fi

if ! node -e 'const [major] = process.versions.node.split("."); process.exit(Number(major) >= 20 ? 0 : 1)'; then
    echo "Node.js 20 or newer is required." >&2
    exit 1
fi

npm --prefix email_service ci
echo "Nodemailer sidecar dependencies installed."
