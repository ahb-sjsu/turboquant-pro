-- tq_compress refuses what tqvector cannot hold: 0 dimensions or more than
-- 65,535 (the dimension is stored as u16; 65,537 used to read back as 1).
\set ON_ERROR_STOP on
SET client_min_messages = warning;

SELECT array_length(tq_decompress(tq_compress(array_fill(1::float4, ARRAY[65535]))), 1) = 65535 AS ok \gset
\if :ok
\else
  \echo FAIL: 65,535 dimensions did not round-trip
  SELECT 1/0;
\endif

DO $$
BEGIN
  PERFORM tq_compress(array_fill(1::float4, ARRAY[65537]));
  RAISE EXCEPTION 'FAIL: 65,537 dimensions accepted';
EXCEPTION WHEN others THEN
  IF SQLERRM LIKE 'FAIL:%' THEN RAISE; END IF;
END $$;

DO $$
BEGIN
  PERFORM tq_compress('{}'::float4[]);
  RAISE EXCEPTION 'FAIL: an empty array accepted';
EXCEPTION WHEN others THEN
  IF SQLERRM LIKE 'FAIL:%' THEN RAISE; END IF;
END $$;

\echo PASS dimensions
