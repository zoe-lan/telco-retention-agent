# Deployment: Render

The app is one Docker container. `render.yaml` (a Render Blueprint) describes the whole service, so a deployment
is a few clicks and every later push to `main` redeploys automatically.

**Live:** https://telco-retention-agent.onrender.com (deployed 15 Dec 2026)

| | |
|---|---|
| Host | Render web service, free plan (0.1 CPU, 512 MB; the app uses about 100 MB) |
| Region | Singapore |
| Build | `Dockerfile`: installs dependencies, validates the data, trains and evaluates the models |
| Health check | `GET /api/health` |
| Secrets | `ANTHROPIC_API_KEY`, entered in the Render dashboard, never stored in git |
| Limits | 6 questions per visitor per minute, 300 per day in total (`AGENT_RATE_PER_MIN`, `AGENT_DAILY_CAP`) |

**Free-plan behaviour:** the service sleeps after 15 minutes without visitors; the next visit wakes it in about a minute.

## First deployment

1. Push the repository to GitHub.
2. In the Render dashboard choose **New → Blueprint** and connect the GitHub repository. Render reads `render.yaml`.
3. When asked, paste the Anthropic API key into `ANTHROPIC_API_KEY` and approve. Render builds the image
   (about 5 minutes the first time) and starts the service.
4. Open the service URL and check `…/api/health` returns `{"status":"ok",...}`.

Without an API key, the app still runs, and the AI analyst shows as turned off.

## Updating

Push to `main`. Render rebuilds and redeploys; GitHub Actions runs the tests on the same push.

## Evaluating the deployed AI analyst

```bash
make eval-deployed URL=https://<your-service>.onrender.com
```

This asks the 27 evaluation questions over HTTP, about 11 seconds apart to respect the rate limit, and writes
`evals/results/latest_remote.md`.

## Running elsewhere

Any Docker host works:

```bash
docker build -t retention .
docker run -p 7860:7860 -e ANTHROPIC_API_KEY=... retention
```

## Costs

Hosting is free. Each question to the AI analyst makes a few model calls; the page shows the estimated cost of every
answer, and the daily cap bounds the total. A monthly spend limit in the Anthropic Console is a second safety net.
