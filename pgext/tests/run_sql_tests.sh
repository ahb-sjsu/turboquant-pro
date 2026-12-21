#!/usr/bin/env bash
# Run the SQL tests in tests/sql against a throwaway PostgreSQL cluster.
#
# Builds the extension, writes its SQL with the library's absolute path in
# place of $libdir, and loads that into a fresh cluster in a temporary
# directory: nothing is installed into the system PostgreSQL.
#
#   PG_BIN=/usr/lib/postgresql/16/bin bash tests/run_sql_tests.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PG_BIN=${PG_BIN:-/usr/lib/postgresql/16/bin}
PG_MAJOR=${PG_MAJOR:-16}
export PGRX_PG_CONFIG_PATH=${PGRX_PG_CONFIG_PATH:-$PG_BIN/pg_config}

cargo build --release --no-default-features --features "pg$PG_MAJOR"
LIB="$PWD/target/release/libtqvector.so"
TMP=$(mktemp -d)
trap '"$PG_BIN/pg_ctl" -D "$TMP/data" -m immediate stop >/dev/null 2>&1 || true; rm -rf "$TMP"' EXIT
sed "s|\\\$libdir/tqvector|$LIB|g" sql/tqvector--0.1.0.sql > "$TMP/ext.sql"

"$PG_BIN/initdb" -D "$TMP/data" -A trust -U tq >/dev/null
"$PG_BIN/pg_ctl" -D "$TMP/data" -l "$TMP/pg.log" -w \
  -o "-k $TMP -c listen_addresses='' -p 54329" start >/dev/null
export PGHOST=$TMP PGPORT=54329 PGUSER=tq

fail=0
for t in tests/sql/*.sql; do
  db=t_$(basename "$t" .sql)
  "$PG_BIN/createdb" "$db"
  "$PG_BIN/psql" -q -X -v ON_ERROR_STOP=1 -d "$db" -f "$TMP/ext.sql" >/dev/null
  if ! "$PG_BIN/psql" -X -d "$db" -f "$t" > "$TMP/$db.out" 2>&1; then
    fail=1
  fi
  grep -q "^PASS " "$TMP/$db.out" || fail=1
  cat "$TMP/$db.out"
done
exit $fail
