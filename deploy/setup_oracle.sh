#!/usr/bin/env bash
# One-time setup on an Oracle Cloud Ubuntu VM (ARM "Ampere A1" or x86). Run from the project folder:
#   bash deploy/setup_oracle.sh
# Installs Docker, opens ports 80/443 in the VM firewall, creates .env with a secret key, and starts the app with HTTPS.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v docker >/dev/null; then
  echo "== Installing Docker"
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi

echo "== Opening ports 80 and 443 in the VM firewall (Oracle Ubuntu images block them by default)"
for p in 80 443; do
  sudo iptables -C INPUT -p tcp --dport $p -j ACCEPT 2>/dev/null || sudo iptables -I INPUT 6 -p tcp --dport $p -j ACCEPT
done
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y iptables-persistent >/dev/null
sudo netfilter-persistent save

if [ ! -f .env ] || ! grep -q '^IMI_LAN_TOKEN=.' .env; then
  ip=$(curl -fsS https://api.ipify.org)
  token=$(openssl rand -hex 16)
  {
    echo "IMI_LAN_TOKEN=$token"
    echo "IMI_DOMAIN=${ip//./-}.sslip.io"     # free name that points to this server's IP, so HTTPS works without buying a domain
  } >> .env
  chmod 600 .env
fi
mkdir -p data
sudo chown -R 1000:1000 data                   # the app runs as user 1000 inside the container

echo "== Building and starting (first build ~10 minutes)"
sudo docker compose -f deploy/docker-compose.oracle.yml --env-file .env up -d --build

set -a; . ./.env; set +a
echo
echo "Done. Open this link once on your phone and PC (it saves the key in the browser):"
echo "   https://$IMI_DOMAIN/?token=$IMI_LAN_TOKEN"
echo "Keep this link secret. The first start downloads data and trains models (~30 minutes)."
echo "Logs:   sudo docker logs -f imi-ai"
