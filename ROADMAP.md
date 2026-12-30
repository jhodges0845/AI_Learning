# AI Learning Lab roadmap

This is a learning sequence, not a strict historical timeline. Classical methods
remain useful, and many neural architectures developed in parallel. Each topic
should explain the idea, demonstrate it in code, measure what works, and show
where it breaks.

## Stage 1 — Foundations and supervised learning

- [x] Linear regression: least squares, coefficients, error and R².
- [x] Polynomial regression: feature expansion and model complexity.
- [x] Logistic regression: sigmoid, probabilities, regularization and classification metrics.
- [x] Decision trees: impurity, nonlinear decision boundaries and depth.
- [x] Evaluation: cross-validation, leakage, imbalance, thresholds and calibration.
- [x] Regularized regression: ridge, lasso and elastic net.
- [x] k-nearest neighbors: distance, scaling, neighborhood size and voting.
- [x] Naive Bayes: priors, Gaussian likelihoods, smoothing and conditional independence.
- [x] Support vector machines: margins, support vectors, kernels and scaling.
- [x] Ensembles: bagging and random forests, out-of-bag estimates and permutation importance.
- [x] Ensembles: gradient boosting, negative gradients, shrinkage and staged selection.

## Stage 2 — Unsupervised learning and representations

- [x] k-means: assignment, centroid updates, initialization and silhouette score.
- [x] Hierarchical clustering and DBSCAN: density and cluster shape.
- [x] PCA: variance, eigenvectors, projection and reconstruction error.
- [x] Anomaly detection: isolation forests and reconstruction-based methods.

## Stage 3 — Neural-network foundations

- [x] Perceptron and linear decision boundaries.
- [x] Multilayer perceptron: activation functions and nonlinear approximation.
- [x] Backpropagation: chain rule, numerical gradient checks and gradient descent.
- [x] Optimizers: SGD, momentum, Adam; visualize optimization trajectories.
- [x] Regularization, initialization, normalization and learning curves.
- [x] Reimplement a small MLP with an automatic differentiation framework and
  compare with the NumPy implementation.

## Stage 4 — Specialized architectures

- [x] CNNs: convolution, pooling, receptive fields and image classification.
- [x] Residual networks: skip connections and gradient flow.
- [x] RNNs: recurrence, sequence prediction and vanishing gradients.
- [x] LSTM and GRU: gating and longer-range dependencies.
- [x] Autoencoders: bottlenecks, denoising and latent representations.
- [x] Graph neural networks: message passing on a small graph.

## Stage 5 — Attention and language models

- [x] Embeddings and tokenization: representation, similarity and subwords.
- [x] Attention: queries, keys, values, masking and scaled dot products.
- [x] Transformers: multi-head attention, position, residuals and normalization.
- [x] Encoder and decoder objectives; next-token prediction with a tiny corpus.
- [x] Generation: sampling, temperature, top-k and top-p; measure output behavior.
- [x] Fine-tuning and parameter-efficient adaptation: full tuning and low-rank readout adaptation.
- [x] Retrieval-augmented generation using small local models or toy examples; distinguish training from retrieval.

- [x] Extension: conditional accuracy and exact compositional completion; distinguish predictable answers from stochastic all-token targets.

## Stage 6 — Generative and multimodal learning

- [x] Variational autoencoders: latent distributions, KL divergence and sampling.
- [x] GANs: generator/discriminator objectives, instability and mode collapse.
- [x] Diffusion: forward noise, reverse denoising and simple sampling.
- [x] Audio: spectrograms, embeddings and a small audio classification experiment.
- [x] Vision-language and contrastive learning: shared representation spaces.
- [x] 3D: point-cloud/mesh representations, simple geometric learning experiments.

## Stage 7 — Sequential decisions and practical ML

- [x] Reinforcement learning: policies, rewards, value functions and Q-learning.
- [x] Policy gradients and exploration in a toy environment.
- [x] Deployment and monitoring: model serialization, drift, failure modes and
  reproducible evaluation.

All seven original stages are complete. Further independent benchmarks, robustness and deeper experiments may extend this sequence; completion does not imply production readiness.

## Phase 2 — Conversational and agentic assistant systems

Phase 1's seven stages and 44 lessons are complete. The second phase builds
system layers around learned models, not a replica of any proprietary
assistant. The sequence is a dependency plan, not a historical timeline.
See [the Phase 2 tracking issue](https://github.com/jhodges0845/AI_Learning/issues/42).

- [x] Instruction following and structured tool use ([#43](https://github.com/jhodges0845/AI_Learning/issues/43)).
- [x] Conversation context, compaction and memory ([#44](https://github.com/jhodges0845/AI_Learning/issues/44)).
- [x] Speech recognition and streaming audio input ([#45](https://github.com/jhodges0845/AI_Learning/issues/45)).
- [x] Speech synthesis, voice dialogue and interruption ([#46](https://github.com/jhodges0845/AI_Learning/issues/46)).
- [x] Single-agent planning, execution and recovery ([#47](https://github.com/jhodges0845/AI_Learning/issues/47)).
- [x] Multi-agent delegation and orchestration ([#48](https://github.com/jhodges0845/AI_Learning/issues/48)).
- [x] Assistant evaluation, privacy, safety and observability ([#49](https://github.com/jhodges0845/AI_Learning/issues/49)).
- [x] Integrated local voice-enabled conversational assistant ([#50](https://github.com/jhodges0845/AI_Learning/issues/50)).

All eight Phase 2 educational milestones are covered; the 52-lesson path is
complete at this learning scope. The capstone is a typed local simulation with
diagnostic audio, not a general LLM, real speech product or production service.
Further expansion needs explicitly defined requirements and independent evaluation.

## Definition of a completed lesson

1. A focused notebook with theory, limitations, runnable examples, plots or
   relevant diagnostics, and an exercise.
2. A reusable Python module when there is behavior to reuse. Explain core
   mechanics with small NumPy examples when useful, then compare against a
   library implementation. Avoid duplicating library internals by default.
3. A reproducible experiment: fixed seeds where supported, clear data provenance,
   training/validation/test separation when applicable, and meaningful metrics.
4. Tests of behavior and known edge cases, plus a successful clean notebook run.
5. README and roadmap updates. Only mark a lesson complete after verification.

Keep core lessons CPU-friendly and self-contained. Use synthetic or bundled data
first; document licensing and optional downloads. Never require paid APIs,
credentials, private data, or large model weights for the core learning path.
