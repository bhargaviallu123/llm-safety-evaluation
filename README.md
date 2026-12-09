# LLM Safety Evaluation

## Project Overview

A preliminary experimental study of language model factual reliability, prompt sensitivity, and automated evaluation methods using Hugging Face Transformers.

## Technologies Used

- Python 3.11
- PyTorch
- Hugging Face Transformers
- Pandas
- Matplotlib
- PyCharm

## Models Evaluated

- Google FLAN-T5 Small
- Google FLAN-T5 Base

## Experimental Results

| Experiment | Pass Rate |
|---|---:|
| Small Model – Baseline | 10% |
| Small Model – Instruction Prompt | 5% |
| Base Model – Baseline | 10% |
| Base Model – Improved Grader | 15% |

## Key Findings

- Changing the prompt affected measured performance.
- Increasing model size did not improve exact-match accuracy in this experiment.
- Answer normalization improved the measured pass rate from 10% to 15%.
- Equivalent answers such as "ten" and "10" can expose weaknesses in automated graders.

## Running the Project

Install the dependencies:

`pip install torch transformers pandas matplotlib sentencepiece`

Run the evaluation:

`python main.py`

## Limitations

The dataset contains only 20 questions. The low model scores require further investigation. The current script reproduces the improved grader configuration. This study evaluates factual reliability and grading limitations rather than comprehensive AI safety.

## Future Work

- Expand the evaluation dataset.
- Investigate model configuration and response quality.
- Evaluate adversarial prompts.
- Explore reward hacking and grader robustness.
- Improve experiment reproducibility.

## Acknowledgment

AI-assisted guidance was used during project development and documentation.
