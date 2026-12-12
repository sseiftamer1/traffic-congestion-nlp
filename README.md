# Traffic Congestion Classification from Tweets

Classifies traffic-related tweets into **low / medium / high congestion** and compares two fine-tuning approaches:

- **DistilBERT (distilbert-base-uncased)** with standard full fine-tuning
- **Mistral-7B-Instruct-v0.2** with LoRA (parameter-efficient fine-tuning; about 0.09% of parameters trained), loaded in 4-bit

## Pipeline

1. Clean tweets (lowercasing, removing URLs, mentions, hashtags, emojis and punctuation)
2. Assign congestion labels
3. Split into train / validation / test sets
4. Handle class imbalance (oversampling and class-weighted loss)
5. Fine-tune and evaluate with accuracy, precision, recall, F1 and confusion matrices

## Notebooks

- `nlp.ipynb` - main experiments
- `nlpbalanced.ipynb` - experiments on the class-balanced dataset

Both were run on Google Colab with a GPU; the dataset path points to Google Drive and needs to be changed to run locally.

## Dataset

[Traffic analysis Twitter dataset](https://www.kaggle.com/datasets/mounicapremkumar/traffic-analysis-twitter-dataset) on Kaggle.

## Limitations

- Congestion labels were generated with keyword rules (e.g. "accident", "blocked" -> high), so models partly learn to reproduce those rules. Human-annotated labels would be needed for a meaningful accuracy figure.
- The test split is small and very imbalanced (it contains only one medium-congestion tweet), so per-class metrics are not reliable.

## Team

NLP module project, The British University in Egypt (2025-2026): Adel Emad, Islam Ashraf, Ahmed Ghoneam, Ahmed Shaker, Seifeldin Tamer.
