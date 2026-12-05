# Decisions
_Newest first. One entry per decision: what was asked, what we chose, why. Never edit old entries. Add a new one that supersedes them._

## 2026-12-04: Mixed project type and two PR templates
Asked: Which project type, and which PR template?
Chose:
- Type: mixed (pipeline + analysis + reporting app later), scaffolded as `pipeline`, since the Alpaca data load is what everything else depends on.
- PR templates: both. C Data is the default (`.github/pull_request_template.md`), and B Standard is available at `.github/PULL_REQUEST_TEMPLATE/standard.md`. Each PR uses the one that fits.
Why: Some modules move data on a schedule, some produce analysis, and a reporting view may come later. Many PRs won't touch data, so forcing the data sections on every PR adds noise.

## 2026-12-04: Project setup choices
Asked: How should this project be set up? (/project-format-toolkit:project-starter interview)
Chose:
- Type: pipeline
- Data storage: PostgreSQL 16 via Docker Compose + Alembic migrations (default)
- PR template: C Data
- Deploy: none
- GitHub Issues: off (default)
Why: Postgres gives the Alpaca loader, backtests and a later reporting app one shared, versioned store; running by hand is enough until a nightly load is needed.
