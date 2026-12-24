# speed378: speed at fixed recall and bytes in RAM, against peer libraries

The harness of issue #378. The design, the bars and the checks are registered in
[`docs/PREREG_speed_memory.md`](../../docs/PREREG_speed_memory.md). This directory holds
the code that carries it out. No result is in it yet.

| File | What it does |
|---|---|
| `config.json` | Every registered number: arms, recall targets, thread counts, CPU pins, repeats, seeds, bars, checks |
| `families.py` | The method families and their registered grid of builds and search points |
| `stage.py` | Writes each arm's corpus, queries, exact top-10 and query split, and the sha256 manifest |
| `build.py` | Builds one index in its own process and records time, peak memory and bytes on disk |
| `measure.py` | Loads one index in its own pinned process and measures RAM, recall, throughput and latency at every search point |
| `run.py` | Orders the processes: builds, the calibration wave, and the five interleaved timed repeats |
| `score.py` | Applies the registered selection, memory matching, verdicts and checks, and writes `scored.json` |
| `common.py` | Shared pieces: staged data, recall, the one rerank routine, temperature and memory probes |

## Running it (Linux, on the benchmark machine)

```bash
R=/path/with/room            # about 60 GB for the staged arms, plus the indexes
python stage.py --root $R    # stage the four arms and compute exact neighbours
python stage.py --root $R --manifest     # DATA_MANIFEST.json: commit before building
python run.py list  --root $R            # the registered grid
python run.py build --root $R
python run.py time  --root $R --calibration   # sizes the run; not part of the result
python run.py time  --root $R            # the five timed repeats
python score.py $R
```

`python stage.py --root $R --smoke` stages a synthetic arm of 30,000 rows
(`--arm smoke-64` then selects it everywhere). It checks the harness and is never part
of a result.

The environment needs `numpy`, `h5py`, `faiss-cpu`, `rabitqlib`, `scann`, `usearch` and
`scalable-vs`, at the versions the registration pins, and turboquant-pro installed from
this checkout with its kernel built (`python -m turboquant_pro._adc`). A family whose
library is missing fails alone and is reported as missing.

Every step resumes: a staged arm, a built index and a finished measurement are skipped
when they exist.
