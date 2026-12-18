# Antibes WebApp

## Local development

- Develop and test the Django application on the MacBook Pro. Never edit application source code directly on the production Raspberry Pi.
- From the repository root, run `source .venv/bin/activate` before running Django commands.
- Run the tests relevant to your changes locally before deployment.

## Production

Raspberry Pi 5 (P1) serves [app.antibesln.com](https://app.antibesln.com/).
Gunicorn runs inside the `webapp` tmux session.

For a release, push `master` from the MacBook Pro to GitHub, then pull the same
commit on P1. Both checkouts use the `github` remote.

## Deployment and restart

Deploy or restart the application only when the user explicitly requests it.
Follow the appropriate skill for the full procedure.

- **Deploy new code** using [deploy-raspberry](.agents/skills/deploy-raspberry/SKILL.md).
  Confirm whether the release requires database changes or migrations before
  deploying. The standard deployment procedure does not run migrations.
- **Restart the existing application** using [restart-raspberry](.agents/skills/restart-raspberry/SKILL.md).
  Use the code already on P1. Do not pull changes or reboot the Pi.

After either operation, verify that Gunicorn stays running and the website
returns the expected application content. After a deployment, also verify a
representative CSS or JavaScript file.
