# AI Learning Lab

![Python Tests](https://github.com/jhodges0845/AI_Learning/actions/workflows/tests.yml/badge.svg)

A hands-on Python repository for learning machine learning by building, testing, and organizing algorithms into a reusable project structure.

Rather than treating machine learning as a collection of isolated notebooks, this project is structured around **supervised learning, unsupervised learning, neural networks, shared utilities, and repeatable demos**. The goal is to understand both the algorithms themselves and how ML code can be organized like maintainable software.

## Current Focus

The supervised foundations, unsupervised learning and neural network lessons include reusable models and hands-on notebooks.
Each new lesson uses seeded data, a reproducible experiment, evaluation metrics,
and visualizations.

| Lesson | Notebook | Implementation |
| --- | --- | --- |
| Linear regression | [01 — Linear regression](notebooks/01_linear_regression.ipynb) | [Python module](supervised/regression/linear_regression.py) |
| Polynomial regression | [02 — Polynomial regression](notebooks/02_polynomial_regression.ipynb) | [Python module](supervised/regression/polynomial_regression.py) |
| Logistic regression | [03 — Logistic regression](notebooks/03_logistic_regression.ipynb) | [Python module](supervised/classification/logistic_regression.py) |
| Decision trees | [04 — Decision trees](notebooks/04_decision_trees.ipynb) | [Python module](supervised/classification/decision_tree.py) |
| Model evaluation | [05 — Model evaluation](notebooks/05_model_evaluation.ipynb) | [Python module](utils/evaluation.py) |
| Regularized regression | [06 — Regularized regression](notebooks/06_regularized_regression.ipynb) | [Python module](supervised/regression/regularized_regression.py) |
| k-nearest neighbors | [07 — Nearest neighbors](notebooks/07_nearest_neighbors.ipynb) | [Python module](supervised/classification/nearest_neighbors.py) |
| Naive Bayes | [08 — Naive Bayes](notebooks/08_naive_bayes.ipynb) | [Python module](supervised/classification/naive_bayes.py) |
| Support vector machines | [09 — Support vector machines](notebooks/09_support_vector_machines.ipynb) | [Python module](supervised/classification/support_vector_machine.py) |
| Bagging and random forests | [10 — Bagging and random forests](notebooks/10_bagging_random_forests.ipynb) | [Python module](supervised/classification/random_forest.py) |
| Gradient boosting | [11 — Gradient boosting](notebooks/11_gradient_boosting.ipynb) | [Python module](supervised/classification/gradient_boosting.py) |
| K-means clustering | [12 — K-means](notebooks/12_kmeans.ipynb) | [Python module](unsupervised/kmeans.py) |
| Hierarchical clustering and DBSCAN | [13 — Hierarchical and density clustering](notebooks/13_hierarchical_dbscan.ipynb) | [Python module](unsupervised/hierarchical_density.py) |
| Principal component analysis | [14 — PCA](notebooks/14_pca.ipynb) | [Python module](unsupervised/pca.py) |
| Anomaly detection | [15 — Anomaly detection](notebooks/15_anomaly_detection.ipynb) | [Python module](unsupervised/anomaly_detection.py) |
| Perceptron | [16 — Perceptron](notebooks/16_perceptron.ipynb) | [Python module](neural_networks/perceptron.py) |
| Multilayer perceptrons and activations | [17 — MLP and activations](notebooks/17_mlp_activations.ipynb) | [Python module](neural_networks/mlp.py) |
| Backpropagation | [18 — Backpropagation](notebooks/18_backpropagation.ipynb) | [Python module](neural_networks/backprop.py) |
| Optimizers: SGD, momentum and Adam | [19 — Optimizers](notebooks/19_optimizers.ipynb) | [Python module](neural_networks/optimizers.py) |
| Regularization, initialization and normalization | [20 — Stable neural training](notebooks/20_regularization_initialization.ipynb) | [Python module](neural_networks/regularization.py) |
| Automatic differentiation (optional) | [21 — Autograd comparison](notebooks/optional/21_autodiff.ipynb) | [Python module](neural_networks/autodiff_mlp.py) |
| Convolutional neural networks | [22 — CNNs](notebooks/22_convolutional_networks.ipynb) | [Python module](neural_networks/cnn.py) |
| Residual networks | [23 — Residual networks](notebooks/23_residual_networks.ipynb) | [Python module](neural_networks/residual.py) |
| Recurrent neural networks | [24 — RNNs and BPTT](notebooks/24_recurrent_networks.ipynb) | [Python module](neural_networks/rnn.py) |
| LSTM and GRU (optional) | [25 — Gated recurrence](notebooks/optional/25_gated_recurrent_networks.ipynb) | [Python module](neural_networks/gated_rnn.py) |
| Autoencoders | [26 — Autoencoders and denoising](notebooks/26_autoencoders.ipynb) | [Python module](neural_networks/autoencoder.py) |
| Graph neural networks | [27 — Graph neural networks](notebooks/27_graph_networks.ipynb) | [Python module](neural_networks/gnn.py) |
| Tokenization and embeddings | [28 — Tokens and embeddings](notebooks/28_tokenization_embeddings.ipynb) | [Tokenizer](language_models/tokenizer.py), [Embeddings](language_models/embeddings.py) |
| Scaled dot-product attention | [29 — Attention](notebooks/29_attention.ipynb) | [Python module](language_models/attention.py) |
| Transformer blocks | [30 — Transformer blocks](notebooks/30_transformer_blocks.ipynb) | [Python module](language_models/transformer.py) |
| Tiny decoder-only LM (optional) | [31 — Next-token training](notebooks/optional/31_tiny_decoder_lm.ipynb) | [Decoder](language_models/decoder.py), [LM data](language_models/lm_data.py) |
| Autoregressive generation (optional) | [32 — Sampling and generation](notebooks/optional/32_generation.ipynb) | [Python module](language_models/generation.py) |
| Fine-tuning and PEFT (optional) | [33 — Adapt a tiny LM](notebooks/optional/33_finetuning_peft.ipynb) | [Python module](language_models/adaptation.py) |
| Retrieval-augmented generation | [34 — RAG evidence pipeline](notebooks/34_retrieval_augmented_generation.ipynb) | [Python module](language_models/retrieval.py) |
| Controlled conditional accuracy (optional) | [35 — Compositional commands](notebooks/optional/35_conditional_accuracy.ipynb) | [Python module](language_models/compositional.py) |
| Variational autoencoder (optional) | [36 — VAE and latent sampling](notebooks/optional/36_variational_autoencoder.ipynb) | [Python module](neural_networks/vae.py) |
| Generative adversarial networks (optional) | [37 — GAN](notebooks/optional/37_gan.ipynb) | [Python module](neural_networks/gan.py) |
| Denoising diffusion (optional) | [38 — Diffusion](notebooks/optional/38_diffusion.ipynb) | [Python module](neural_networks/diffusion.py) |
| Audio features and classification | [39 — Audio features](notebooks/39_audio_features.ipynb) | [Python module](neural_networks/audio_features.py) |
| Vision-language contrastive learning (optional) | [40 — Vision-language](notebooks/optional/40_vision_language.ipynb) | [Python module](neural_networks/vision_language.py) |
| 3D geometric learning | [41 — Meshes and point clouds](notebooks/41_geometry3d.ipynb) | [Python module](neural_networks/geometry3d.py) |
| Reinforcement learning and Q-learning | [42 — Grid MDP and Q-learning](notebooks/42_q_learning.ipynb) | [Python module](reinforcement_learning/q_learning.py) |
| Policy gradients and exploration | [43 — REINFORCE](notebooks/43_policy_gradient.ipynb) | [Python module](reinforcement_learning/policy_gradient.py) |
| Offline deployment and monitoring | [44 — Packaging and monitoring](notebooks/44_deployment_monitoring.ipynb) | [Python module](practical_ml/deployment.py) |

## Phase 2 — Assistant systems

| Lesson | Notebook | Implementation |
| --- | --- | --- |
| Instruction following and structured tool use | [45 — Instruction routing and tool use](notebooks/45_instruction_tool_use.ipynb) | [Python module](assistant_systems/tool_use.py) |
| Conversation context, compaction and memory | [46 — Conversation memory](notebooks/46_conversation_memory.ipynb) | [Python module](assistant_systems/conversation.py) |
| Speech recognition and streaming input | [47 — Speech input](notebooks/47_speech_input.ipynb) | [Python module](assistant_systems/speech_input.py) |
| Speech synthesis, dialogue and interruption | [48 — Speech output](notebooks/48_speech_output.ipynb) | [Python module](assistant_systems/speech_output.py) |
| Single-agent planning and recovery | [49 — Agent loop](notebooks/49_agent_loop.ipynb) | [Python module](assistant_systems/agent_loop.py) |
| Multi-agent coordination | [50 — Multi-agent delegation](notebooks/50_multi_agent.ipynb) | [Python module](assistant_systems/multi_agent.py) |
| Assistant evaluation and safety | [51 — Assistant evaluation](notebooks/51_assistant_evaluation.ipynb) | [Python module](assistant_systems/assistant_evaluation.py) |
| Local assistant capstone | [52 — Local assistant](notebooks/52_local_assistant.ipynb) | [Python module](assistant_systems/local_assistant.py) |

Lesson 45 uses a small learned intent classifier and a keyword baseline with
a deterministic allowlisted sandbox dispatcher. It illustrates the difference
between supervised routing, structured arguments, validation, confirmation and
grounded results; it does not train a general-purpose instruction-following LLM.

Lesson 46 compares a sliding window with explicit structured memory and lexical
retrieval under a toy-token budget. On eight scripted dialogues at 220 units,
exact current-fact recall is 0/8 versus 6/8, with two paraphrase misses and
52.9% retrieval precision for compaction. These measure context selection,
not LLM answer accuracy. The lab demonstrates corrections, provenance, isolated
sessions, and explicit source deletion; it does not promise semantic redaction.

Lesson 47 uses original non-musical diagnostic noise bursts, log-mel acoustic
prototypes and CTC-style greedy collapse, with a spectral centroid baseline.
On 64 held-out synthetic sequences the log-mel model recognizes 63/64
exactly; token edit error is 1/192. A short endpoint timeout truncates
utterances. These are controlled symbol metrics, not human speech WER/CER.
No microphone, recorded voices, new dependency or network service is required.

Lesson 48 synthesizes original diagnostic vowels with explicit duration and gain,
and exercises a bounded output queue, partial/final input, stale-output
rejection and barge-in. Both simulated playback strategies pass 32/32 fixed
timing cases; mean first output is 35 ms streaming versus 122.5 ms buffered,
with at most 9 ms simulated cancellation dispatch. These are scheduler
measurements, not real device or speech-quality results.

Lesson 49 compares fixed, reactive and planner/executor policies in a local
simulated inventory sandbox with explicit permission, idempotent actions,
checkpoints, retries and cancellation. Both retry policies satisfy 48/48
fixed cases versus 32/48 for the fixed workflow; planned execution uses 76
tool calls versus 88 for reactive. These are deterministic test outcomes,
not general LLM-agent accuracy or production safety guarantees.

Lesson 50 uses a deterministic coordinator/worker simulation with task dependencies,
attenuated delegation, typed handoffs, provenance, retries, conflict detection
and virtual-time scheduling. Reviewed parallel execution satisfies 36/36
fixed scenarios versus 24/36 for the unreviewed policies, at extra job cost.
Normal-case virtual times are 12 (single), 6 (specialist sequential), 4
(specialist parallel) and 6 (reviewed parallel) ticks. These fixed simulated
results do not measure real agent intelligence or throughput.

Lesson 51 runs 21 independent golden contracts against earlier components,
including grounding, permission, memory, voice turns and agent recovery.
On 147 deliberate synthetic defect probes, status-only flags 21, output-only
84, and the full output/trace/budget contract 147. All accept 42 benign
probes. These are known mutation detection results, not general safety
or assistant accuracy; trace metadata is allowlisted and bounded.

Lesson 52 composes the actual educational components into a bounded local
text-command session, with optional read-only synthetic diagnostic audio,
explicit corrected memory, grounded retrieval, tool consent, bounded agent
and reviewed worker execution, interruption and metadata-only progress.
On 18 fixed scripts (61 turns) it matches 60/61 turns and 17/18 scripts.
The text reference is 3/3 and diagnostic read-only commands 8/9; the known
miss safely abstains. These are controlled fixture outcomes, not general
assistant or speech accuracy. No external actions, real voice recordings,
services or additional dependencies are required.

## Learning Roadmap

Stages 1–7 of the original roadmap are completed, including a trained tiny causal language model and a transparent local retrieval-augmented evidence pipeline. No production-scale model is claimed. See the [detailed roadmap](ROADMAP.md) for the path from classical ML through
unsupervised learning, neural-network foundations, CNNs, recurrent networks,
autoencoders, transformers, generative models, multimodal AI and reinforcement learning.

## Project Structure

```text
AI_Learning/
├── .github/workflows/tests.yml
├── main.py
├── supervised/
│   ├── regression/
│   │   ├── linear_regression.py
│   │   ├── polynomial_regression.py
│   │   └── regularized_regression.py
│   └── classification/
│       ├── base.py
│       ├── logistic_regression.py
│       ├── decision_tree.py
│       ├── nearest_neighbors.py
│       ├── naive_bayes.py
│       ├── support_vector_machine.py
│       ├── random_forest.py
│       └── gradient_boosting.py
├── tests/
│   ├── test_linear_regression.py
│   ├── test_supervised_models.py
│   ├── test_evaluation.py
│   ├── test_regularized_regression.py
│   ├── test_nearest_neighbors.py
│   ├── test_naive_bayes.py
│   ├── test_support_vector_machine.py
│   ├── test_random_forest.py
│   ├── test_gradient_boosting.py
│   ├── test_kmeans.py
│   ├── test_hierarchical_density.py
│   ├── test_pca.py
│   ├── test_anomaly_detection.py
│   ├── test_perceptron.py
│   ├── test_mlp.py
│   ├── test_backprop.py
│   ├── test_optimizers.py
│   ├── test_regularization.py
│   ├── test_cnn.py
│   ├── test_residual.py
│   ├── test_rnn.py
│   ├── test_autoencoder.py
│   ├── test_gnn.py
│   ├── test_language_tokens.py
│   ├── test_attention.py
│   ├── test_transformer.py
│   ├── test_lm_data.py
│   ├── test_generation.py
│   └── test_retrieval.py
├── unsupervised/
│   ├── kmeans.py
│   ├── hierarchical_density.py
│   ├── pca.py
│   └── anomaly_detection.py
├── neural_networks/
│   ├── perceptron.py
│   ├── mlp.py
│   ├── backprop.py
│   ├── optimizers.py
│   ├── regularization.py
│   ├── autodiff_mlp.py
│   ├── cnn.py
│   ├── residual.py
│   ├── rnn.py
│   ├── gated_rnn.py
│   ├── autoencoder.py
│   ├── vae.py
│   ├── gan.py
│   ├── diffusion.py
│   ├── audio_features.py
│   ├── vision_language.py
│   ├── geometry3d.py
│   └── gnn.py
├── language_models/
│   ├── tokenizer.py
│   ├── embeddings.py
│   ├── attention.py
│   ├── transformer.py
│   ├── lm_data.py
│   ├── decoder.py
│   ├── generation.py
│   ├── toy_corpus.py
│   ├── toy_decoder.py
│   ├── adaptation.py
│   └── retrieval.py
├── reinforcement_learning/
│   ├── q_learning.py
│   └── policy_gradient.py
├── practical_ml/
│   └── deployment.py
├── assistant_systems/
│   ├── tool_use.py
│   ├── conversation.py
│   ├── speech_input.py
│   ├── speech_output.py
│   ├── agent_loop.py
│   ├── multi_agent.py
│   ├── assistant_evaluation.py
│   └── local_assistant.py
├── tests_autodiff/                # optional framework parity tests
├── notebooks/
│   └── optional/                 # opt-in dependency notebooks
├── scripts/check_notebooks.py
├── ROADMAP.md
├── utils/
│   └── evaluation.py
├── requirements.txt
└── README.md
```

Some modules are intentionally present as placeholders for future learning milestones. The repository is a living learning project rather than a finished ML framework.

## Why This Repository Exists

My primary background is software engineering, systems integration, automation, and architecture. This project is my workspace for building a stronger understanding of machine learning from the implementation level upward.

The emphasis is not only on calling ML libraries, but also on understanding:

- How training and evaluation pipelines fit together
- How model quality is measured
- How data preparation affects results
- How ML experiments can become reusable software components
- How automated testing applies to ML-oriented code
- How traditional machine learning connects to neural networks and modern AI systems

## Technology

The current environment includes:

- Python
- NumPy
- pandas
- Matplotlib
- seaborn
- scikit-learn
- pytest
- GitHub Actions
- JupyterLab
- TensorFlow
- XGBoost

## Getting Started

### 1. Create a virtual environment

```bash
python -m venv venv
```

### 2. Activate it

macOS / Linux:

```bash
source venv/bin/activate
```

Windows PowerShell / Command Prompt:

```bash
venv\Scripts\activate
```

Git Bash on Windows:

```bash
source venv/Scripts/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements-core.txt
# Optional: install jupyterlab for the interactive notebook interface
python -m pip install jupyterlab
```

### 4. Run the tests

```bash
python -m pytest -q
```

### 5. Run the current demo

```bash
python main.py
```

The demo trains and evaluates the current linear regression implementation and displays the resulting visualization.

## Automated Validation

The repository includes a GitHub Actions workflow that runs the test suite on pushes to `main` and `learning/**` branches, and on pull requests to `main`. This keeps the learning project grounded in the same repeatable validation practices used in production software development.

Tests cover data generation, reproducibility, splitting, training state, prediction behavior, metrics, coefficients, probability normalization, scaling without leakage, tree depth, out-of-fold predictions, binary metrics, ridge closed-form agreement, coefficient shrinkage, and sparsity. CI also executes every notebook in a fresh kernel. Run the same notebook check locally with:

```bash
python scripts/check_notebooks.py
```

The original `requirements.txt` includes optional heavier frameworks for future lessons. The lightweight core requirements are sufficient for all core notebooks and tests (default pytest discovers `tests/`).

### Optional framework lessons 21, 25, 31, 32, 33, 35, 36, 37, 38 and 40: HIPS Autograd

After installing `requirements-core.txt` in the same environment, install the pinned CPU wheel separately. Autograd 1.9.1 is a small pure-Python wheel with NumPy as its only mandatory dependency; Python 3.11 is supported by the [release metadata](https://pypi.org/project/autograd/1.9.1/) and [package configuration](https://github.com/HIPS/autograd/blob/v1.9.1/pyproject.toml). No TensorFlow, CUDA or model downloads are required.

```bash
python -m pip install --no-deps --only-binary=:all: --require-hashes -r requirements-autodiff.txt
python -m pip check
python -m pytest -q tests_autodiff
python scripts/check_notebooks.py --autodiff
```

The separate bounded CI job always executes these tests and all optional notebooks on CPU. The default notebook command runs the core notebooks and prints the optional command; it does not silently skip a required framework test.

## Jupyter Setup

With the virtual environment activated:

```bash
pip install ipykernel
python -m ipykernel install --user --name=ai-learning
jupyter lab
```

Select the `ai-learning` kernel from Jupyter when working with notebooks.

## Project Status

This repository is intentionally iterative. New algorithms will be added as I work through them, with an emphasis on keeping implementations organized, understandable, tested, and reusable instead of accumulating disconnected experiments.

## Next Milestones

The original 44-lesson roadmap and all eight Phase 2 educational milestones
are covered by 52 runnable notebooks. The [Phase 2 tracking issue](https://github.com/jhodges0845/AI_Learning/issues/42)
and [capstone](https://github.com/jhodges0845/AI_Learning/issues/50) describe the original scope.
Further work can deepen independent evaluation and integrate appropriately
licensed local models or real device adapters under separate requirements.
The project remains CPU-friendly and does not claim production readiness.

See [ROADMAP.md](ROADMAP.md) for the full sequence and lesson acceptance criteria.
