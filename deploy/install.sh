#!/usr/bin/env bash
# One-shot installer for a fresh Ubuntu 22.04/24.04 server (run as root).
#   curl -fsSL https://raw.githubusercontent.com/ofakyle11/trading/main/deploy/install.sh | bash -s -- <dashboard-password>
# or, after cloning:  sudo bash deploy/install.sh <dashboard-password>
#
# Result: the bot runs 24/7 as systemd service "trading-bot" (auto-restart, survives reboots),
# and the dashboard is served over HTTPS at https://<server-ip>.sslip.io behind a login
# (user "admin", the password you pass). Port 8787 itself is never exposed.
set -euo pipefail

PASS="${1:-}"
if [[ -z "$PASS" ]]; then echo "usage: install.sh <dashboard-password>"; exit 1; fi
REPO="${REPO:-https://github.com/ofakyle11/trading.git}"
APP=/opt/trading
DATA=/var/lib/trading

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y python3 python3-venv python3-pip git curl debian-keyring debian-archive-keyring apt-transport-https ufw

# Caddy (automatic HTTPS)
if ! command -v caddy >/dev/null; then
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' > /etc/apt/sources.list.d/caddy-stable.list
  apt-get update -y && apt-get install -y caddy
fi

id bot >/dev/null 2>&1 || useradd --system --create-home --shell /usr/sbin/nologin bot
mkdir -p "$DATA" && chown bot:bot "$DATA"

if [[ -d "$APP/.git" ]]; then git -C "$APP" pull --ff-only; else git clone "$REPO" "$APP"; fi
chown -R bot:bot "$APP"
sudo -u bot python3 -m venv "$APP/.venv"
sudo -u bot "$APP/.venv/bin/pip" install -q --upgrade pip
sudo -u bot "$APP/.venv/bin/pip" install -q -r "$APP/requirements.txt"

# optional secrets (ANTHROPIC_API_KEY=...) go in $DATA/.env, readable only by the bot
touch "$DATA/.env" && chown bot:bot "$DATA/.env" && chmod 600 "$DATA/.env"

cp "$APP/deploy/trading-bot.service" /etc/systemd/system/trading-bot.service
systemctl daemon-reload
systemctl enable --now trading-bot

IP="$(curl -fsS https://api.ipify.org || hostname -I | awk '{print $1}')"
HOST="${IP//./-}.sslip.io"
HASH="$(caddy hash-password --plaintext "$PASS")"
cat > /etc/caddy/Caddyfile <<EOF
$HOST {
    basic_auth {
        admin $HASH
    }
    reverse_proxy 127.0.0.1:8787
}
EOF
systemctl restart caddy

ufw allow OpenSSH >/dev/null; ufw allow 80/tcp >/dev/null; ufw allow 443/tcp >/dev/null; ufw --force enable >/dev/null

echo
echo "Done. Dashboard: https://$HOST   (user: admin)"
echo "Logs:   journalctl -u trading-bot -f"
echo "Update: cd $APP && sudo -u bot git pull && systemctl restart trading-bot"
