# Fieldwork

Installable phone app. Static files only: no server, so it never "spins up".
After the first open it runs entirely from your phone, even offline. Your data stays on the phone.

## Put it online (GitHub Pages, free, one time)
1. Create a new GitHub repo, e.g. `fieldwork`.
2. Upload every file in this folder to the repo root.
3. Repo Settings → Pages → Source: "Deploy from a branch" → Branch: `main`, folder `/ (root)` → Save.
4. Wait a minute. Your app is at `https://<your-username>.github.io/fieldwork/`.

## Install on your phone
- iPhone: open the link in Safari → Share → Add to Home Screen.
- Android: open in Chrome → menu → Install app.

## Moving data
Settings (gear) → Copy backup, then Restore from backup on the other device.

## Other apps in this repo
- **Nemesis** (AI rival): `https://<your-username>.github.io/fieldwork/nemesis/`
- **Second Brain** (notes): `https://<your-username>.github.io/fieldwork/brain/`
- **Dry Run** (rehearse real conversations): `https://<your-username>.github.io/fieldwork/dryrun/`
- **Palate** (personal taste model): `https://<your-username>.github.io/fieldwork/palate/`. Its movie & TV catalog is built weekly by the `Palate catalog` GitHub Action, which needs a `TMDB_API_KEY` repo secret.

- **Bench** (accounting AI benchmark runner): `https://<your-username>.github.io/fieldwork/bench/`. Runs the tax suites from the public skills repo through OpenRouter (pinned to one host, with cost per case and per correct check, and a spend cap) or on any model Puter hosts, and grades them against the answer keys. The OpenRouter key stays in the browser. Not an installed app; results stay in the browser until you download them.

Each installs separately (open its link, then Add to Home Screen) and keeps its own data on the phone.
