# Intra-Response Reasoning Agreement

**Investigating Intra-Response Reasoning Agreement as a Measure of Mathematical Confidence in Large Language Models**

**Authors:** Jiaxing Rong and Brendan Coughlan  
**Project:** Graduate Natural Language Processing course, December 2026

## Overview

This project investigates whether semantic reasoning events within a single large language model (LLM) response can provide a useful signal of mathematical answer correctness.

Rather than sampling multiple responses, the proposed framework analyzes a single reasoning trace, extracts structured reasoning events, tracks supporting and competing mathematical evidence, and calculates agreement scores.

The study evaluates three agreement metrics on 50 held-out AIME problems using GPT-OSS 120B. Results suggest that derivation agreement alone provides limited predictive information, while incorporating mathematical verification offers preliminary improvements in discrimination.

## Research Question

Can intra-response reasoning agreement serve as a useful measure of mathematical confidence in large language models?

The objectives are to:

- Extract semantic reasoning events from unstructured reasoning traces.
- Track candidate answers and their supporting evidence over time.
- Compare raw, strict, and weighted agreement metrics.
- Evaluate the relationship between agreement and answer correctness.
- Investigate potential implications for adaptive reasoning and early stopping.

## Methodology

```mermaid
flowchart TD
    A[AIME Problem] --> B[LLM Solver]
    B --> C[Reasoning Trace]
    C --> D[Reasoning Segmentation]
    D --> E[Semantic Event Extraction]
    E --> F[Event Validation and Evidence Tracking]
    F --> G[Agreement Scores]
    B --> H[Final Answer Parsing]
    H --> I[Correctness Evaluation]
    J[Ground Truth] --> I
    G --> K[Statistical Analysis]
    I --> K
    K --> L[Visualization]
```

Ground-truth answers are used for evaluation, not for generation, event extraction, or agreement scoring. The analysis is performed after generation; it is not an online early-stopping system.

### Reasoning Events

| Event | Description | Effect |
|---|---|---|
| Discovery | Establishes a candidate answer | Adds derivation evidence |
| Confirmation | A distinct derivation supports an existing candidate | Adds derivation evidence |
| Contradiction | A distinct derivation establishes a competing candidate | Adds competing evidence |
| Verification | A substantive check supports an existing derivation | Adds weighted evidence |
| Repetition | Restates existing evidence | No additional weight |
| Retraction | Invalidates previously established evidence | Removes evidence and dependent checks |

Reasoning traces are divided into numbered segments of up to 800 characters. The extractor identifies events and references their source segments. Event positions are approximated using segment-end character offsets normalized by total reasoning length.

Structural validation checks event references and evidence dependencies. It does not establish mathematical correctness or semantic extraction accuracy.

### Agreement Metrics

Let $N_a$ be the number of active derivations supporting candidate answer $a$, and $N$ the total number of active derivations.

**Raw agreement**

$$A_{raw}(a)=\frac{N_a}{N}$$

Measures the proportion of active derivations supporting the candidate.

**Strict agreement**

$$A_{strict}(a)=\frac{N_a+\alpha}{N+\alpha+\beta}$$

Introduces smoothing to account for limited evidence.

**Weighted agreement**

$$A_{weighted}(a)=\frac{W_a+\alpha}{W+\alpha+\beta}$$

Here, $W_a$ is the active evidence weight supporting candidate $a$, and $W$ is the total active evidence weight. Derivations receive weight 1.0, verifications receive weight 0.5, and repetitions receive no additional weight. Retractions remove invalidated evidence and dependent verifications.

The experiment uses $\alpha=\beta=1$. Scores are undefined when the relevant evidence set is empty. These are heuristic evidence scores, not calibrated probabilities of correctness.

## Experimental Setup

| Parameter | Configuration |
|---|---|
| Dataset | `project-numina/aimo-validation-aime` |
| Final evaluation sample | 50 questions, excluding pilot questions |
| Solver | `openai/gpt-oss-120b` |
| Extractor | `openai/gpt-oss-120b` |
| API provider | OpenRouter |
| Reasoning effort | Medium (both models) |
| Temperature | 0 |
| Solver maximum tokens | 16,384 |
| Extractor maximum tokens | 8,192 |
| Segmentation | Paragraph-based, maximum 800 characters |
| Processing | Post-generation |
| Verification weight | 0.5 |

## Results

### Solver Performance

| Metric | Result |
|---|---:|
| Total questions | 50 |
| Correct answers | 38 |
| Incorrect answers | 9 |
| Unanswered questions | 3 |
| Overall accuracy | 76.00% |
| Completed-response accuracy | 80.85% |
| Completion rate | 94.00% |
| Agreement score coverage | 90.00% |

### Reasoning Event Extraction

| Event | Extracted | Applied |
|---|---:|---:|
| Discovery | 47 | 46 |
| Confirmation | 0 | 0 |
| Contradiction | 5 | 4 |
| Verification | 26 | 24 |
| Repetition | 12 | 0 |
| Retraction | 1 | 1 |
| **Total** | **91** | **75** |

All 91 events referenced valid segments. Four events were rejected, and 12 repetitions were intentionally non-scoring. Structural validation rate was 95.60%. Of the 75 applied state changes, 74 added evidence and one retracted evidence.

### Agreement Evaluation

Predictive evaluation uses 45 completed responses with available agreement scores (38 correct, 7 incorrect).

| Metric | Raw | Strict | Weighted |
|---|---:|---:|---:|
| Mean, correct | 0.9605 | 0.6535 | 0.6786 |
| Mean, incorrect | 1.0000 | 0.6667 | 0.6735 |
| ROC-AUC | 0.4605 | 0.4605 | **0.6259** |
| Spearman correlation | -0.1147 | -0.1147 | 0.1749 |
| Spearman p-value | 0.4531 | 0.4531 | 0.2505 |

### Key Findings

- All seven scored incorrect responses exhibited perfect raw agreement, demonstrating that internal consistency does not guarantee correctness.
- The extractor identified no independent confirmations, limiting the discriminative power of derivation-based metrics.
- Incorporating verification increased observed ROC-AUC by approximately 0.165, but the improvement has not been established as statistically significant.
- The median first accepted discovery occurred at 91.37% of normalized reasoning progress, suggesting potential limitations for candidate-based early stopping.
- None of the reported Spearman correlations were statistically significant at the 0.05 level.

The findings are exploratory and should not be interpreted as establishing a reliable confidence estimator.

## Repository Structure

```text
intra-response-agreement/
├── data/
│   ├── aime_questions.jsonl
│   └── aime_final_questions.jsonl
├── prompts/
│   ├── generation.txt
│   └── extraction.txt
├── src/
│   ├── prepare_data.py
│   ├── generate.py
│   ├── answer_parser.py
│   ├── reasoning_segments.py
│   ├── extract.py
│   ├── event_positions.py
│   ├── confidence.py
│   ├── run_experiment.py
│   ├── evaluate.py
│   └── plot_results.py
├── experiments/
│   ├── aime_final_results.jsonl
│   └── evaluation/
│       ├── summary.json
│       ├── responses.csv
│       ├── events.csv
│       └── figures/
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

Python 3.10 or later is recommended. From the repository root, create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Required packages include `openai`, `datasets`, `python-dotenv`, `pandas`, `numpy`, `matplotlib`, `scipy`, `scikit-learn`, and `tqdm`.

### API Configuration

Create a `.env` file in the repository root:

```dotenv
OPENROUTER_API_KEY=your_api_key_here
```

Never commit `.env` or API credentials to version control. An API key is required for generation and extraction, but not for offline evaluation or plotting.

## Usage

### 1. Prepare the Dataset

```bash
python src/prepare_data.py
```

For reproduction, preserve the original 50-question evaluation JSONL file and exclude pilot questions. Verify the preparation script's sample size and output path before generating a new sample.

### 2. Run the Experiment

Ensure `run_experiment.py` points to the intended final dataset and output file.

```bash
python src/run_experiment.py --limit 50
```

This stage generates mathematical responses, extracts reasoning events, computes agreement scores, and saves JSONL records. It requires API access and incurs usage costs. Preserve the original results for exact offline reproduction; new generations may differ even at temperature zero.

### 3. Evaluate Existing Results

```bash
python src/evaluate.py --input experiments/aime_final_results.jsonl --output experiments/evaluation
```

Outputs:

- `summary.json`: aggregate experimental statistics.
- `responses.csv`: response-level metrics.
- `events.csv`: event-level evidence and retrospective agreement trajectories.

### 4. Generate Figures

```bash
python src/plot_results.py
```

To select individual reasoning trajectories:

```bash
python src/plot_results.py --questions aime_052 aime_012 aime_036 aime_062
```

Figures are exported as PNG and PDF files under `experiments/evaluation/figures/`.

## Visualizations

The plotting pipeline generates solver performance, mean agreement, score distributions, ROC curves, ROC-AUC comparison, event frequencies, individual agreement trajectories, discovery positions, and reasoning length versus weighted agreement.

Trajectories track the eventual final answer retrospectively. They should not be interpreted as online predictions available at the corresponding generation positions.

## Limitations

- Small evaluation sample and only seven scored incorrect responses.
- Semantic extraction accuracy has not been formally validated against human annotations.
- A single model family is used for both solving and extraction.
- Verification weights and smoothing parameters are heuristic.
- Missing agreement scores may introduce selection bias.
- Recognized derivations and checks are not necessarily independent or mathematically valid.
- No comparison with established confidence estimation baselines or calibrated probabilities.
- Post-generation processing does not demonstrate actual early-stopping performance or computational savings.

## Future Work

- Evaluate extraction precision, recall, and inter-annotator agreement using human-annotated reasoning traces.
- Expand the evaluation across datasets, models, and reasoning-effort settings.
- Compare against verbalized confidence, self-consistency, and other uncertainty estimation baselines.
- Investigate different types and weights of mathematical verification.
- Evaluate statistical uncertainty and selective prediction on independent data.
- Develop and test online reasoning monitoring and adaptive stopping.

## Conclusion

Intra-response reasoning agreement provides a framework for analyzing mathematical evidence within LLM-generated reasoning. The experiment finds that consistency alone is insufficient for predicting correctness, while semantic distinctions between derivations and verifications may provide additional predictive information. Further validation is necessary before these scores can be used as dependable confidence estimates.

## Acknowledgments

This project was developed as part of a graduate Natural Language Processing course. It uses the [AIMO validation AIME dataset](https://huggingface.co/datasets/project-numina/aimo-validation-aime), [GPT-OSS 120B](https://huggingface.co/openai/gpt-oss-120b), and [OpenRouter](https://openrouter.ai/).
