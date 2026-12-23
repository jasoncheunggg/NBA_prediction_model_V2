# NBA props

A local tool for checking player-prop lines. Rules and architecture: [CLAUDE.md](CLAUDE.md).
Model results: [docs/results.md](docs/results.md).

## Every day

Start Docker Desktop, then from this folder:

```bash
docker compose up -d
.venv/bin/python -m ml.data.update                                  # VPN OFF, about a minute
.venv/bin/python -m ml.data.ingest_injuries --start-date 2026-12-23 # last date you ran it; VPN on or off
.venv/bin/python -m app.main                                        # http://127.0.0.1:8000
```

Run the injury command again close to tip-off for late scratches. The page picks up new data
by itself; refresh it.
