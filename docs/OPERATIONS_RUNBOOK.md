# Operations runbook

This runbook covers the single-instance Render deployment and offline Linux
install. Vet AI Tutor is a study aid, not a diagnostic or treatment service.
Do not use it to make clinical decisions.

## Render cloud deployment

1. Review `render.yaml` and create the Blueprint in Render. The service is
   intentionally one instance with one Uvicorn process and a persistent disk;
   SQLite, Chroma, and the in-process rate limiter/cache/metrics are not a
   multi-replica architecture.
2. Attach the persistent disk at `/var/data` and set the Blueprint's `sync:
   false` values in Render's secret/environment UI before the first deploy:
   - `VET_CORS_ORIGINS`: the exact public HTTPS origin, with no wildcard.
   - `VET_ACCOUNT_PUBLIC_URL`: that same public HTTPS origin.
   - `VET_ADMIN_TOKEN`: a unique random value of at least 32 characters.
   - SMTP host, username/password (if required by the provider), and verified
     sender address.
   - `VET_OLLAMA_BASE_URL` and `VET_OLLAMA_API_KEY`: an HTTPS model endpoint
     with a valid certificate and a bearer key. Restrict its network access to
     the application where possible.
3. Deploy the service. Render uses `/live` for process liveness so an empty
   first-run index does not prevent the service from starting. `/health` is
   expected to return 503 until a valid index is installed.
4. In Render's Shell, create `/var/data/patch_signing_public.pem` by pasting
   the release's public PEM block (never the private key):

   ```bash
   install -d -m 700 /var/data
   cat > /var/data/patch_signing_public.pem <<'PUBLIC_KEY'
   -----BEGIN PUBLIC KEY-----
   PASTE_THE_RELEASE_PUBLIC_KEY_BODY_HERE
   -----END PUBLIC KEY-----
   PUBLIC_KEY
   chmod 644 /var/data/patch_signing_public.pem
   ```

5. Seed `/var/data/chroma_db` by uploading a signed initial Chroma
   release built from approved sources:

   ```bash
   curl --fail-with-body \
     -H "X-Admin-Token: ${VET_ADMIN_TOKEN}" \
     -F "patch=@./approved-initial-release.zip" \
     https://YOUR_RENDER_HOST/knowledge/update
   ```

   Run this from an operator machine with the token supplied by a secret
   manager, not committed to shell history or source control. Confirm the
   response reports the expected release version and `/health` is ready. Do
   not put the signing private key on the web service.
6. Confirm the cloud profile remains enabled, auth is `required`, cookies are
   secure, unsigned patches and token echo are disabled, and only the
   persistent volume contains mutable application data. Render's `PORT` is
   used unless `VET_API_PORT` is explicitly supplied.
7. Check `/live` for process liveness and `/health` for readiness. Readiness
   must return HTTP 200 and report a loaded index before routing users to the app.
   Test account registration, email verification, sign-in, recovery, an
   authenticated question, citations, `/history`, and admin access in staging.
8. Keep one instance and one worker. Do not enable horizontal autoscaling:
   session context, rate limits, metrics, and caches are process-local, and
   startup workers do not use a distributed leader-election service.

### Cloud release acceptance

Run before deployment from the repository root:

```bash
cd vet-ai-tutor
uv sync --locked
uv run pytest -q
uv run ruff check .
uv run mypy
uvx --from pip-audit==2.9.0 pip-audit --requirement requirements.txt --ignore-vuln PYSEC-2026-311 --ignore-vuln PYSEC-2026-3814 --ignore-vuln PYSEC-2026-3815 --ignore-vuln PYSEC-2026-3813
uvx --from bandit==1.9.4 bandit -r vet_ai_tutor scripts -ll
uv export --format requirements-txt --no-dev --frozen --quiet --output-file /tmp/vet-ai-tutor-requirements.txt
diff -u <(sed '1,2d' requirements.txt) <(sed '1,2d' /tmp/vet-ai-tutor-requirements.txt)
```

CI also runs Gitleaks. The four explicit pip-audit exceptions are Chroma's
separate HTTP server/API advisories; this app uses Chroma embedded and must not
start or expose `chroma run`. Remove those exceptions as soon as upstream fixes
are available, and treat any move to a Chroma server as security-blocked until
then.

The disk is not a backup. Configure a separate encrypted backup destination
with a 35-day expiry. The proposed initial recovery objectives are RPO 24 hours
and RTO 4 hours; these are targets, not verified guarantees, until a restore
rehearsal has completed and the elapsed restore time is recorded.

## Backup, restore, and incident handling

- Stop the API before backing up `/var/data`; SQLite and Chroma must be
  captured together. Create and verify a local archive with:

  ```bash
  python scripts/backup_data.py backup --source /var/data --archive /secure/backups/vet-ai-tutor.tar.gz
  python scripts/backup_data.py verify --archive /secure/backups/vet-ai-tutor.tar.gz
  ```

  Copy the verified archive to an encrypted, access-controlled off-instance
  destination. The script's checksums detect accidental corruption; they do
  not authenticate an archive against a malicious replacement.
- For a restore rehearsal, stop the API and extract only to a new empty staging
  directory:

  ```bash
  python scripts/backup_data.py restore --archive /secure/backups/vet-ai-tutor.tar.gz --destination /var/restore-staging
  ```

  Verify the staged SQLite database and Chroma index before replacing the
  active volume contents. Do not merge a restore into a non-empty data
  directory. Record elapsed time and the restored index/database versions.
- Keep backups encrypted and restrict access to named operators.
- Record backup timestamp, index version, checksum, operator, and result.
  Expire backups after 35 days and verify expiry with the backup provider.
- Rehearse restore at least quarterly in an isolated service: restore the
  SQLite database and Chroma directory together, verify `/health`, sign in
  using a test account, query a known source, and record actual RPO/RTO.
- In an incident, disable public access first, preserve relevant audit logs,
  rotate the admin/SMTP/model credentials, and restore only a verified backup.
  Do not restore an unsigned or untrusted index.
- Render's platform log retention is not a durable audit export. Configure
  export to an institution-approved log destination, retain request IDs, and
  alert a named operator on readiness failures, model outages, and backup
  failures before calling the service production-ready.

## Privacy, consent, and retention policy

- Chat content is sensitive educational data. Tell users before collection
  where the service is hosted, who administers it, and how to request export
  or deletion. Do not use chat content for model training.
- Cloud accounts are authenticated. Chat synchronization is a separate,
  explicit opt-in and remains off by default. Never expose a student's chat to
  instructors or administrators through classroom record views.
- Retention limits (owner decision D7), enforced automatically by the API's
  maintenance task (`vet_ai_tutor/accounts/maintenance.py`), which runs a
  minute after start-up and then every `VET_MAINTENANCE_INTERVAL` seconds
  (default daily): stored chat history 180 days (`VET_RETENTION_CHAT_DAYS`);
  security audit events 365 days (`VET_RETENTION_AUDIT_DAYS`); sync outbox
  events 30 days after the sync server acknowledged them
  (`VET_RETENTION_OUTBOX_DAYS`). Expired sessions and single-use codes are
  removed on the same run, and the database is compacted afterwards. Index
  backups: the newest 3 are kept after each rebuild or patch (`VET_BACKUP_KEEP`);
  a rebuild or patch larger than 2 GB or 100,000 chunks is refused
  (`VET_MAX_INDEX_MB`, `VET_MAX_INDEX_CHUNKS`). Account and study records are
  deleted on a verified user request unless a documented legal/institutional
  retention duty applies.
- Authenticated users can download their JSON records through `GET
  /account/export`; the response excludes password hashes, TOTP seeds, and
  bearer tokens. Users can delete their chat history and turn chat sync on or
  off. Backups an operator copies elsewhere (for example with
  `scripts/backup_data.py`) are outside the app and must be expired by hand.
- Obtain explicit institutional approval for the retention periods, consent
  wording, data-processing responsibilities, and incident notification policy
  before enrolling real students.

## Clinical governance

- A qualified veterinary reviewer must approve source provenance, evaluation
  answers, and quiz content before publication. Keep the reviewer identity,
  date, source/page, and decision with each reviewed artifact.
- Review updates for clinical accuracy and supersession; publish only through
  signed releases. Maintain a rollback copy and record the release version.
- The answer checks are heuristic safeguards, not clinical validation. Users
  must verify claims against cited source material and a qualified clinician.
  Escalate unsupported drug/dose claims as a release-blocking safety defect.

## Offline distribution support

The supported offline target is Linux x86_64 with the matching Python runtime
and a compatible Ollama Linux `.deb`/model store. Windows, macOS, ARM, and
cross-architecture bundles are not supported by the current builder. Build on
an internet-connected machine for the same target architecture, include the
trusted public key and approved models, and test installation and signed update
verification on a clean target before distribution.
