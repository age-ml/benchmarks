# HAMLET and MLZero

Both are part of the paper campaign's `full` profile and are skipped by `short`. **Neither has been
run from this repository yet**: the adapters are tested against stand-ins that follow the sources of
HAMLET 1.0.0 and of the adapted MLZero. Try one small dataset before a whole campaign.

Both run in Podman containers with a limit of 50 GB of memory and the profile's workers as CPUs. They
get the development rows and the shared folds. The final test rows follow after the choice, without
labels, and all scores of MLZero and all test scores are computed here. A run without the programs
below stops before its first cell. Use `--system` to leave these systems out.

## HAMLET

It needs Java 11 or later and one released jar, whose container image it downloads by itself:

~~~bash
curl -LO https://github.com/QueueInc/HAMLET/releases/download/1.0.0/hamlet-1.0.0-all.jar
podman pull ghcr.io/queueinc/automl-container:1.0.0   # so that no cell pays for the download
export AGEML_HAMLET_JAR=$PWD/hamlet-1.0.0-all.jar
~~~

HAMLET calls `docker`; a small script passes its calls to Podman. The container has no network.
HAMLET supports classification only, so it has no cells for regression datasets. Its
[knowledge base](../src/ageml_benchmarks/resources/hamlet/knowledge.txt) offers the paper's space.
Its validation score is its own report of the shared folds.

## MLZero

It needs the adapted version of the paper's experiments, and its image (several GB):

~~~bash
git clone https://github.com/gciatto/experiments-ageml-mlzero-benchmark
cd experiments-ageml-mlzero-benchmark
podman build -f environments/mlzero/Dockerfile -t ageml-mlzero:f228cd7 .
export AGEML_MLZERO_HOME=$PWD      # AGEML_MLZERO_IMAGE names another image
~~~

Its README says how to warm the package cache, which stays in `artifacts/cache` there. MLZero
accepts only ten folds. It writes and runs code and installs packages during its search, so that
container has a network, and it holds the model's API key, if there is one. The model's server must be
reachable from inside a container, so `localhost` does not work as its address.

The full campaign takes up to 45 hours for each language model of MLZero.
