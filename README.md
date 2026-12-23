# NBA props

A local tool for checking player-prop lines. Rules and architecture: [CLAUDE.md](CLAUDE.md).
Model results: [docs/results.md](docs/results.md).
How the model and app work: [docs/how-it-works.md](docs/how-it-works.md).

## Every day

Start Docker Desktop, then from this folder:

```bash
docker compose up -d
.venv/bin/python -m app.main       # http://127.0.0.1:8000
```

Leave it running. It catches up on anything missed when it starts, then checks every 15
minutes for finished games and new injury reports. The bottom of the page says when it last
checked and whether anything went wrong.

It updates results, player form, schedule, rosters and injuries. It does not retrain the
model; [docs/results.md](docs/results.md) shows why that is not needed after every game.

With the VPN on, only injury reports update. To update by hand:

```bash
.venv/bin/python -m ml.daily              # everything, VPN OFF
.venv/bin/python -m ml.daily --injuries   # injury reports only
```
