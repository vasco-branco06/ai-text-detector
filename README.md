# AI text detector

Paste English text and get one of three answers: **likely human**, **likely AI** or **unsure**, with a chart of which tokens pulled the answer each way. It runs on your computer. The text is not sent anywhere and is not saved.

It is a learning project. Treat the answer as a signal, never as proof, and do not use it to accuse anyone.

![Token chart in compare mode, two scientific abstracts](docs/img/compare.jpg)

*Compare mode: one human and one AI scientific abstract. The top two panels show one dot per token; the bottom panel overlays both texts.*

## Run it

You need [git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/). No API key, no GPU.

```sh
git clone https://github.com/vasco-branco06/ai-text-detector
cd ai-text-detector
uv run python app/server.py
```

Wait for the address to appear, then open http://127.0.0.1:8000. The first start installs the dependencies and downloads two small language models (about 520 MB) from Hugging Face, which takes a few minutes.

Tested on Windows 11 with a CPU. Other systems are untested; on Linux the default PyTorch package also pulls GPU libraries, which is a much larger download.

## What you get

- A verdict with the probability and the two cut-off values for that text length.
- The strongest words in each direction and a heatmap over the text.
- One dot per token, above the line towards AI and below towards human.
- A second box to compare two texts on the same scale.

Texts under 100 words are always "unsure". A check takes a few seconds; two texts of 20,000 characters take about a minute.

## How it works

Two small language models (SmolLM2-135M and its instruct version) read the text and report how predictable each token was. Those statistics feed a logistic regression with 23 features. The model is linear, so each token's contribution to the score is exact. That shows what moved the score, not why the text was written that way.

"Unsure" is the band between two thresholds, set per text length so that the upper end of the 95% interval for humans flagged as AI stays at or under 2%.

## Results

On the calibration set (1620 human and 1620 AI texts, news and reviews, GPT-4 and Mistral). The thresholds were chosen on this same set, so these numbers are optimistic.

| | |
|---|---|
| Human texts flagged as AI | 0.8% (95% interval 0.5% to 1.4%) |
| AI texts caught | 62.6% |
| Human texts confirmed as human | 50.7% |
| AI texts called human | 1.9% |
| Answered "unsure" | 42.0% |

On 3888 essays by school students learning English ([ELLIPSE](https://github.com/scrosseye/ELLIPSE-Corpus)): 0.3% flagged as AI (0.2% to 0.6%), 70.8% confirmed human, 28.9% unsure.

On topics or generators left out of training (validation inside the training data, AI caught when 2% of humans are flagged): 76% on unseen topics and 77% on unseen generators on average. About a dozen feature sets were compared this way, so treat these as optimistic too.

A separate sealed test set exists and has not been opened yet.

## Where it fails

- Some generators slip through: Cohere is caught only 38% of the time when unseen.
- On unseen topics, the cut-off carried over from training flags 3.3% of humans, above the 2% target.
- Texts of 400 words or more are still "unsure" 45% of the time on the calibration set, and only 57% of the AI ones are caught.
- No AI text in the calibration set is 500 words or longer, so the answer for very long texts is less tested.
- Edited or paraphrased AI text, and models unlike those in training, can pass as human.
- Formal, formulaic or non-native writing can be flagged.
- English only.

## Data and licences

Code: MIT, see [LICENSE](LICENSE). Data and models, with versions and hashes: [LICENSES.md](LICENSES.md). No dataset text is stored in this repository; `weights/` holds only the trained coefficients and thresholds.

## Development

```sh
uv run pytest -q --ignore=tests/test_data_splits.py
uv run ruff check .
uv run python scripts/eval/guard.py
```

`guard.py` is a quality check: it fails if more than 2% of the non-native human essays would be called AI. It needs the built data.
`tests/test_data_splits.py` checks the training data, which is not in the repository. It runs with a plain `uv run pytest -q` once you have built the data.

To rebuild from the public data, run the scripts in `scripts/data/`, then `scripts/model/train.py`, then `scripts/eval/evaluate.py calibration --calibrate`. A model you train is saved in `artifacts/` and used instead of the one in `weights/`.
