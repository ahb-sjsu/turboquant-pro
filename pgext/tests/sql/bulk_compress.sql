-- tq_bulk_compress: names are identifiers, ids and vectors are data.
-- Run by tests/run_sql_tests.sh against a throwaway cluster.
\set ON_ERROR_STOP on
SET client_min_messages = warning;

CREATE TABLE canary (x int);
CREATE SCHEMA "Odd Schema";
CREATE TABLE "Odd Schema"."Src ""T""" (id text, "Emb Col" float4[]);
INSERT INTO "Odd Schema"."Src ""T""" VALUES
  ('plain', ARRAY[1, 0, 0, 0, 0, 0, 0, 0]::float4[]),
  ('x''); DROP TABLE canary; --', ARRAY[0, 1, 0, 0, 0, 0, 0, 0]::float4[]),
  ('$1 $$ \\', ARRAY[0, 0, 1, 0, 0, 0, 0, 0]::float4[]);

-- Quoted, schema-qualified names are read as SQL reads them.
SELECT tq_bulk_compress('"Odd Schema"."Src ""T"""', '"Emb Col"', '"Odd Schema".dst', 3, 2) = 3 AS ok \gset
\if :ok
\else
  \echo FAIL: expected 3 rows
  SELECT 1/0;
\endif

-- Hostile ids arrive as data, byte for byte, and the canary survives.
SELECT count(*) = 3 AS ok FROM "Odd Schema".dst d
  JOIN "Odd Schema"."Src ""T""" s USING (id) \gset
\if :ok
\else
  \echo FAIL: ids changed on the way through
  SELECT 1/0;
\endif
SELECT count(*) AS c FROM canary \gset

-- The stored vectors are the compressed source vectors.
SELECT bool_and(tq_dim(d.tqv) = 8 AND abs(tq_cosine_sim(d.tqv, tq_compress(s."Emb Col", 3)) - 1) < 1e-6) AS ok
  FROM "Odd Schema".dst d JOIN "Odd Schema"."Src ""T""" s USING (id) \gset
\if :ok
\else
  \echo FAIL: stored vectors differ from tq_compress of the source
  SELECT 1/0;
\endif

-- Text that is not a name is refused before any SQL is built from it.
\set ON_ERROR_STOP off
SELECT tq_bulk_compress('canary; DROP TABLE canary', 'x', 'dst2');
SELECT tq_bulk_compress('canary', 'x) FROM canary; DROP TABLE canary; --', 'dst2');
SELECT tq_bulk_compress('canary', 'x', 'dst2 (y int); DROP TABLE canary; --');
SELECT tq_bulk_compress('canary', 'a.b', 'dst2');
SELECT tq_bulk_compress('canary', 'x', 'dst2', 3, 0);
\set ON_ERROR_STOP on
SELECT count(*) AS c FROM canary \gset
SELECT to_regclass('dst2') IS NULL AS ok \gset
\if :ok
\else
  \echo FAIL: a refused call created a table
  SELECT 1/0;
\endif

-- Mixed dimensions are an error, not a silently wrong batch.
CREATE TABLE mixed (id text, v float4[]);
INSERT INTO mixed VALUES ('a', ARRAY[1, 2, 3]::float4[]), ('b', ARRAY[1, 2]::float4[]);
\set ON_ERROR_STOP off
SELECT tq_bulk_compress('mixed', 'v', 'mixed_tq');
\set ON_ERROR_STOP on

\echo PASS bulk_compress
