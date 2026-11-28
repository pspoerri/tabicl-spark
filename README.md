# tabicl-spark

[TabICL](https://github.com/soda-inria/tabicl) — the tabular in-context-learning
foundation model (ICML 2025/2026) — as Spark ML estimators for **PySpark on
Databricks**: `TabICLClassifier` and `TabICLRegressor`. DataFrames in,
DataFrames out. Targets **Spark 4.1** (Databricks Runtime 18 / serverless
environment version 5, Spark Connect) and classic clusters.

This project uses **TabICLv2**: it requires `tabicl>=2.1`, whose default
checkpoints are `tabicl-classifier-v2-20260212.ckpt` and
`tabicl-regressor-v2-20260212.ckpt`.

TabICL is an in-context learner: there is no gradient training. `fit` collects
your (bounded-size) training set to the driver — the training data *is* the
model context — and `transform` scores test partitions **in parallel on the
executors**, each running the unmodified `tabicl` package. Predictions are
exactly what you would get from `tabicl.TabICLClassifier` locally.

## Installation

```
pip install tabicl-spark
```

On Databricks, add `tabicl-spark` (plus its automatic dependencies `tabicl`,
`torch`) to:

- **Serverless**: the notebook's *Environment* side panel, or
- **Classic clusters**: cluster libraries (PyPI), or `%pip install tabicl-spark`
  in the notebook.

### Using straight from the repo (no wheel, no pip install of tabicl-spark)

You can run `tabicl_spark` directly from a clone of this repository — e.g. a
[Databricks Git folder](https://docs.databricks.com/aws/en/repos/) — without
building or installing anything:

1. **Clone the repo into your workspace**: *Workspace → Create → Git folder*
   and point it at this repository (or copy the `src/tabicl_spark/` directory
   into your workspace as workspace files).

2. **Install the `tabicl` dependency on the compute.** This one cannot be
   avoided — it pulls in torch, which has native libraries and must exist on
   every node:
   - serverless: add `tabicl` in the notebook's *Environment* side panel,
   - classic: cluster library (PyPI: `tabicl`) or `%pip install tabicl`.

3. **Point the driver at the repo's `src/` directory and import:**

   ```python
   import sys
   sys.path.append("/Workspace/Users/you@example.com/tabicl-spark/src")

   from tabicl_spark import TabICLClassifier
   ```

That is all — the executors do **not** need `tabicl_spark` on their
`sys.path`. On import, the package registers itself with cloudpickle for
*by-value* serialization, so its code travels inside the Spark task closures
(and the fitted model travels as a session artifact / broadcast). This works
on serverless and classic clusters alike; it is verified by the zero-install
test in CI (`tests/test_zero_install.py`).

Use this mode for development and iteration; prefer the wheel for production
jobs (versioned, reviewable dependency instead of a mutable workspace path).

## Usage

```python
from tabicl_spark import TabICLClassifier

clf = TabICLClassifier(
    labelCol="churned",
    # featuresCols=[...],      # default: every column except the label
    # any tabicl.TabICLClassifier kwarg passes through:
    n_estimators=8,
    # device="cuda",           # on GPU clusters
)

model = clf.fit(train_df)      # collects <= maxTrainRows rows to the driver
scored = model.transform(test_df)   # distributed inference
scored.select("churned", "prediction", "probability").show()

model.classes_                 # class order of the probability array
```

- Feature columns may be **numeric, string, boolean, or decimal** — strings are
  ordinal-encoded by tabicl itself, nulls/NaNs are handled natively; booleans
  and decimals are scored as numbers (the columns themselves pass through
  `transform` unchanged, except decimal features, which come back as double). Datetime
  columns are ignored (convert them to numeric features first).
- The label column can be any type, including strings; `prediction` comes back
  in the label's type. `probability` is `array<double>` ordered like
  `model.classes_`.
- The first `fit` downloads the ~110 MB checkpoint from Hugging Face; pass
  `model_path="/Volumes/.../tabicl-classifier-v2-20260212.ckpt"` to load from
  Unity Catalog storage instead.

### Regression

```python
from tabicl_spark import TabICLRegressor

reg = TabICLRegressor(
    labelCol="price",
    quantiles=[0.1, 0.5, 0.9],   # optional: prediction intervals
    # outputType="median",       # point prediction: "mean" (default) or "median"
    # any tabicl.TabICLRegressor kwarg passes through (n_estimators, device, ...)
)

model = reg.fit(train_df)
scored = model.transform(test_df)
scored.select("price", "prediction", "quantiles").show()
```

- The label column must be numeric; `prediction` is `double`.
- TabICL regression predicts a full conditional distribution, so quantiles are
  essentially free: with `quantiles=[...]` the model adds a `quantiles`
  column (`array<double>`, ordered like the requested levels) in the same
  inference pass — handy for prediction intervals.
- The regressor uses its own checkpoint
  (`tabicl-regressor-v2-20260212.ckpt`, downloaded on first `fit`).

### Scoring without a Python UDF

`transform` scores in a Python UDF (`mapInPandas`), which Databricks
serverless caps at 1 GiB per sandbox (see *Sizing and performance*). Two
alternatives avoid the UDF:

**Driver-side scoring** — single-node, eager, writes to a table:

```python
scored = model.transformToTable(test_df, "catalog.schema.scored", mode="overwrite")
```

Rows are streamed to the driver `batchRows` (default 10 000) at a time, scored
in the notebook process and appended to the table; the result is
`spark.table(...)` with the same columns `transform` would produce. Memory is
bounded by the notebook process, not the UDF sandbox, and a GPU notebook
(`device="cuda"`) is used directly. The write is not atomic: a failure
mid-way leaves the chunks already written.

**Model Serving + `ai_query`** — distributed, lazy, needs an endpoint
(`pip install tabicl-spark[serving]` outside Databricks for `mlflow`):

```python
import mlflow

mlflow.set_registry_uri("databricks-uc")
with mlflow.start_run():
    model.logToMlflow(train_df, name="tabicl",
                      registered_model_name="catalog.schema.churn_tabicl")

from mlflow.deployments import get_deploy_client
get_deploy_client("databricks").create_endpoint(
    name="churn-tabicl",
    config={"served_entities": [{
        "entity_name": "catalog.schema.churn_tabicl", "entity_version": "1",
        "workload_size": "Small", "scale_to_zero_enabled": True,
    }]},
)

scored = model.transformWithEndpoint(test_df, "churn-tabicl")   # same columns as transform
```

`logToMlflow` reads only the schema of the DataFrame you pass (for the model
signature). The logged model is self-contained: the serving container needs
neither `tabicl-spark` nor `pyspark`, only the pinned `tabicl`/`torch`
versions it installs itself. Things to know before relying on it:

- **Fit with `kv_cache=True` for serving.** Without it every request
  re-encodes the whole training context, and `ai_query` may send one row per
  request. Measured locally (CPU, 20 features, `n_estimators=2`):

  | Context rows | `kv_cache` | 1 row | 1 000 rows | Model size |
  |---|---|---|---|---|
  | 1 000 | off | 0.47 s | 0.79 s | 106 MiB |
  | 1 000 | on | 0.01 s | 0.36 s | 217 MiB |
  | 10 000 | off | 8.4 s | 9.6 s | 110 MiB |
  | 10 000 | on | 0.03 s | 0.89 s | 1 065 MiB |

  The cache costs roughly 50 MiB per 1 000 context rows per ensemble member,
  so it suits small-to-medium contexts with few estimators; size the endpoint
  accordingly. (`kv_cache=True` speeds up small batches on the other scoring
  paths too, at the same memory price.)
- Features must be numeric, boolean or string; numerics are sent as doubles.
- **Not yet verified on Databricks.** The pyfunc is tested locally (loaded
  and scored in a process without `pyspark`/`tabicl_spark`), and the
  generated `ai_query` expression is checked to parse. Whether `ai_query`
  accepts the multi-column `STRUCT<prediction, probability>` return type and
  null feature values for a custom endpoint is not documented and has not
  been run against a real endpoint.

### Save / load

```python
model.write().save("/Volumes/ml/models/churn_tabicl")

from tabicl_spark import TabICLClassificationModel
model = TabICLClassificationModel.load("/Volumes/ml/models/churn_tabicl")
```

Persistence uses only DataFrame reads/writes, so it works on serverless and
with any storage Spark can reach.

## How it works

| Step | Where | What happens |
|---|---|---|
| `fit` | driver | select features + label, collect up to `maxTrainRows` rows, fit `tabicl.TabICLClassifier` (label encoding, preprocessing, ensemble configs; checkpoint load) |
| serialize | driver | fitted estimator pickled; with `embedModelWeights=True` (default) the checkpoint weights are embedded, so executors need no internet/checkpoint access |
| distribute | — | Spark Connect / serverless: session artifact (uploaded once per session); classic: `SparkContext.broadcast`; fallback: task closure |
| `transform` | executors | `mapInPandas` — each Arrow batch is scored with `predict_proba` against the full training context; results append `prediction` + `probability` columns |
| `transformToTable` | driver | same scoring, in the notebook process, chunk by chunk into a table — no UDF |
| `transformWithEndpoint` | serving endpoint | `ai_query` against the model logged with `logToMlflow` — no UDF |

Executors cache the deserialized model per Python worker, so the load cost is
paid once per worker, not per batch.

## Sizing and performance

- **Training set**: TabICL is benchmarked from ~300 to ~100K training rows and
  up to ~2K features; `maxTrainRows` (default 100 000) guards the driver
  collect. Sample your DataFrame down if it is larger.
- **Every executor scores against the full training context.** Larger test
  batches amortize that cost but need more memory per worker (see the table
  below). On classic clusters with enough executor memory, consider
  `spark.conf.set("spark.sql.execution.arrow.maxRecordsPerBatch", 20000)`
  (default 10 000) if your rows are narrow. Serverless only allows a short
  list of Spark properties; whether this one can be set there is unconfirmed.
- **Serverless memory cap — read this first.** Databricks serverless runs
  PySpark UDFs (which is how `transform` scores) in sandboxes limited to
  **1 GiB**, not configurable. Each scoring worker holds torch, the model
  weights and the training context. Peak RSS of one worker process, measured
  locally (macOS arm64, CPU, 20 features, 1 000-row training context unless
  noted; run-to-run noise is roughly ±150 MiB):

  | State | Peak RSS |
  |---|---|
  | torch + tabicl imported | ~330 MiB |
  | model loaded, nothing scored | ~750 MiB |
  | 100-row batch, `n_estimators=1`, 200-row context | ~830 MiB |
  | 100-row batch, `n_estimators=1` or `2` | ~0.9–1.05 GiB |
  | 100-row batch, `n_estimators=8` | ~1.9 GiB |
  | 100-row batch, `n_estimators=8`, `batch_size=1` | ~1.05 GiB |
  | 10 000-row batch (Spark's default Arrow batch), `n_estimators=1` | ~2.7 GiB |
  | 10 000-row batch, `n_estimators=8`, `batch_size=1` | ~3.3 GiB |

  So the fixed cost alone uses about three quarters of the serverless budget,
  and a default-sized Arrow batch exceeds it several times over: on
  serverless, `UDF_PYSPARK_USER_CODE_ERROR.MEMORY_LIMIT_SERVERLESS` is likely
  for anything but very small contexts and small scoring batches. `batch_size=1`
  (a tabicl kwarg: ensemble members evaluated at once) helps with large
  ensembles. `fit` runs in the notebook process and is not subject to this
  cap. None of this has been verified on Databricks itself yet; for real
  workloads use a classic cluster, or one of the UDF-free paths above
  (`transformToTable`, `transformWithEndpoint`).
- **CPU vs GPU**: serverless compute is CPU. For big contexts, use a classic
  GPU cluster and pass `device="cuda"`; set `spark.task.resource.gpu.amount`
  so tasks don't contend.
- `n_estimators` (default 8) trades accuracy for speed linearly; 2–4 is often
  close in accuracy and much faster on CPU.
- Set `n_jobs` (a tabicl kwarg) to your `spark.task.cpus` to avoid thread
  oversubscription when several tasks share an executor.

## Limitations

- `fit` must hold the training set and the fitted context in driver memory
  (roughly: rows x features x 8 bytes, plus the 110 MB checkpoint).
- On Spark Connect / serverless, the unfitted estimator's
  `write().overwrite().save(path)` fails (Spark's overwrite handling needs the
  JVM); plain `save(path)` to a new path works, as does the **fitted model's**
  save/load, which always overwrites.
- Spark workers run torch single-threaded (Spark sets `OMP_NUM_THREADS=1`),
  so predictions can differ from a multi-threaded local run by float32 noise
  (a few 1e-6).

## Development

```
pip install -e ".[dev]"            # pyspark[connect] 4.1+
export JAVA_HOME=...               # Spark 4.1 needs Java 17 or 21
export PYSPARK_PYTHON=$(which python)   # workers must use the same Python as the driver
export TABICL_CKPT=/path/to/tabicl-classifier-v2-20260212.ckpt  # optional, avoids HF download
pytest
```

`tests/test_connect.py` runs the suite over Spark Connect
(`SparkSession.builder.remote("local[2]")`) to exercise the same code path as
Databricks serverless.
