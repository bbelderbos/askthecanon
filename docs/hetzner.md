# Deploying to Hetzner (fresh start)

Target: Hetzner **CPX12** (1 vCPU, 2 GB RAM, 40 GB disk) with 2 GB swap, Ubuntu 26.04, running
the app with uv + systemd behind Caddy. The old droplet is gone, so this starts with an empty
metrics DB.

## 0. Before you start (laptop)

```bash
uv run main.py sync     # reconcile books/ with library.txt
uv run main.py check    # every book indexed?
```

## 1. Create the server (Hetzner Console)

- New project → Server: Regular Performance, **x86**, **CPX12**, any EU location, image Ubuntu 26.04.
  - Not Arm64: `uv.lock` only has x86 Linux torch wheels.
  - Not 1 GB: torch plus the model need about 1.5 GB.
  - Cost-Optimized CX23 (4 GB, cheaper) is better when it's back in stock.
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

# 2 GB of RAM is tight for torch: swap absorbs startup and traffic spikes
fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
echo '/swapfile none swap sw 0 0' >> /etc/fstab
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
crontab -e
# 0 3 * * * sqlite3 /root/classics/classics.db ".backup /root/backups/classics-$(date +\%F).db" && find /root/backups -mtime +14 -delete
```

## Rescaling

If memory is tight, power off the server and rescale it to CPX22 (4 GB) or CX23 in the Console.
Pick **CPU and RAM only** so the disk stays 40 GB and you can scale back down later.

## Updating

```bash
# code
ssh $HOST 'cd /root/classics && git pull && /root/.local/bin/uv sync --no-dev && systemctl restart classics'

# library: edit library.txt, then
uv run main.py sync && uv run main.py check
rsync -az --delete --exclude '*.txt' books/ $HOST:/root/classics/books/
ssh $HOST systemctl restart classics   # the server keeps the index it loaded at startup
```
