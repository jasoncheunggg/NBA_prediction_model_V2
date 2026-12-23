# NBA props

A local tool for checking player-prop lines. Rules and architecture: [CLAUDE.md](CLAUDE.md).
Model results: [docs/results.md](docs/results.md).

## Every day

Start Docker Desktop, then from this folder:

```bash
docker compose up -d
.venv/bin/python -m ml.daily       # VPN OFF, about a minute
.venv/bin/python -m app.main       # http://127.0.0.1:8000
```

Close to tip-off, pick up late scratches (VPN on or off), then refresh the page:

```bash
.venv/bin/python -m ml.daily --injuries
```
