# Fake News Detection with IBM Granite

This capstone tests whether IBM Granite 3.3‑8B Instruct can classify a news article as `REAL` or `FAKE` and explain its prediction in one response.

[Open the notebook](google_colab_notebook/Rill_or_Fek.ipynb) · [Download the slides](rill_fek_news_ppt.pptx)

**Main finding** — The model often predicted `REAL` for articles from `Fake.csv`. Its explanations were easy to read, but agreement with the dataset labels was low. A plausible explanation alone cannot verify a news story.

## Data and workflow

1. Load [Fake and Real News on Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) in Google Colab with pandas. The source files are `Fake.csv` and `True.csv`.
2. Handle malformed rows and select a sample of articles.
3. Send each sample to IBM Granite through the Replicate API using `langchain_community.llms.Replicate`.
4. Parse the predicted label and explanation. The expected response format is shown below.
5. Compare predictions with the source labels, calculate sample accuracy and plot the label counts.

```json
{
  "label": "FAKE",
  "reason": "Example explanation from the model."
}
```

## Interpreting the results

The labels come from the dataset. The experiment measures agreement with those labels on a sample. It does not independently check claims against external sources. Reviewing misclassified articles by class would help quantify the tendency to predict `REAL`.
