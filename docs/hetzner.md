# Deploying to Hetzner (fresh start)

Target: Hetzner **CAX11** (2 Arm64 vCPU, 4 GB RAM, 40 GB disk) with 2 GB swap, Ubuntu 26.04, running
the app with uv + systemd behind Caddy. The old droplet is gone, so this starts with an empty
metrics DB.

## 0. Before you start (laptop)

```bash
uv run main.py sync     # reconcile books/ with library.txt
uv run main.py check    # every book indexed?
```

## 1. Create the server (Hetzner Console)

- New project → Server: Cost-Optimized, **Arm64 (Ampere)**, **CAX11**, any EU location (Helsinki is
  fine), image Ubuntu 26.04.
  - `uv.lock` has aarch64 CPU torch wheels; the warmup in step 3 confirms the stack loads.
  - Not 1 GB: torch plus the model need about 1.5 GB.
  - Cost-Optimized has limited availability. If CAX11 is out of stock, use Regular Performance
    CPX22 (x86, 4 GB) or CPX12 (2 GB, lean on swap).
- Networking: keep public IPv4 (github.com has no IPv6) and IPv6. No volume needed.
- Add your SSH public key.
- Firewall: allow inbound TCP 22, 80, 443 and ICMP; attach it to the server.
- DNS: point the A records (and AAAA, using the server's IPv6) for `askthecanon.com` and `www`
  at the new server. Do this now so Caddy can get a certificate in step 5.

```bash
export HOST=root@<hetzner-ip>
```

## 2. Provision

```bash
ssh $HOST
apt update && apt upgrade -y
apt install -y caddy sqlite3 libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz-subset0
systemctl disable --now caddy   # until the Caddyfile is in place (step 5)

# safety net for torch startup and traffic spikes
fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
echo '/swapfile none swap sw 0 0' >> /etc/fstab
# the privacy notice promises 14 days of server logs
mkdir -p /etc/systemd/journald.conf.d
printf '[Journal]\nMaxRetentionSec=14day\n' > /etc/systemd/journald.conf.d/retention.conf
systemctl restart systemd-journald
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/bbelderbos/askthecanon.git /root/classics
cd /root/classics && /root/.local/bin/uv sync --no-dev
```

## 3. Index and model

The runtime needs only `.npy`, `.chunks.json` and `.meta.json`; the `.txt` sources are for
re-indexing, so leave them on the laptop.

```bash
# laptop
rsync -az --delete --exclude '*.txt' books/ $HOST:/root/classics/books/

# server: download the model once and confirm the stack loads
ssh $HOST 'cd /root/classics && /root/.local/bin/uv run python main.py check \
  && /root/.local/bin/uv run python -c "from main import embed; embed([\"warmup\"])"'
```

## 4. Service

```bash
ssh $HOST
cat > /etc/classics.env <<EOF
STATS_USER=admin
STATS_PASSWORD=$(openssl rand -base64 24)
RESEND_API_KEY=<resend key>   # login emails; without it links only go to the journal
EOF
chmod 600 /etc/classics.env   # the unit file is world-readable, so the secret lives here
cat /etc/classics.env         # save the password in your password manager

cat > /etc/systemd/system/classics.service <<'EOF'
[Unit]
Description=Classics FastAPI Application
After=network.target

[Service]
User=root
WorkingDirectory=/root/classics
EnvironmentFile=/etc/classics.env
ExecStart=/root/.local/bin/uv run gunicorn web:app -w 1 -k uvicorn.workers.UvicornWorker -b 127.0.0.1:8000
Restart=always

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now classics
journalctl -u classics -f   # wait for "Ready for traffic."
```

Keep `-w 1`: the rate limiter counts in memory, per worker.

## 5. HTTPS

```bash
cat > /etc/caddy/Caddyfile <<'EOF'
askthecanon.com, www.askthecanon.com {
    reverse_proxy 127.0.0.1:8000
}
EOF
systemctl enable --now caddy   # gets the certificate once DNS resolves
```

## 6. Verify

```bash
curl -sI https://askthecanon.com
curl -s "https://askthecanon.com/v1/ask?q=how+to+face+death" | head -c 300
curl -su admin:<password> https://askthecanon.com/api/stats | head -c 300
ssh $HOST free -m   # swap in steady use means it's time to rescale (below)
```

Locally, point `CARDS_RSYNC_DEST` (social pipeline config) at the new IP.

## 7. Back up the metrics DB

`classics.db` is the only state that exists only on the server. Either enable Hetzner backups
(+20%), or snapshot it nightly and pull copies to the laptop now and then:

```bash
ssh $HOST
mkdir -p /root/backups
(crontab -l 2>/dev/null; echo '0 3 * * * sqlite3 /root/classics/classics.db ".backup /root/backups/classics-$(date +\%F).db" && find /root/backups -mtime +14 -delete') | crontab -
# cleanup promised in static/privacy.html (stray questions, stale tokens/sessions);
# after restoring a backup, run it once by hand before starting the service
(crontab -l 2>/dev/null; echo '30 3 * * * cd /root/classics && /root/.local/bin/uv run python db.py') | crontab -
crontab -l   # confirm
```

## Rescaling

If memory is tight, power off the server and rescale it to CAX21 (8 GB) in the Console. Rescaling
stays within Arm64; moving to x86 means a new server. Pick **CPU and RAM only** so the disk stays
40 GB and you can scale back down later.

## Updating

Add an `atc` alias to `~/.ssh/config` (HostName, `User root`, IdentityFile); the recipes use it.

```bash
# code
git push && just deploy

# library: edit library.txt, then
uv run main.py sync && uv run main.py check
just deploy-books   # restarts too: the server keeps the index it loaded at startup
```
