# Next Word Predictor (LSTM)

A word-level LSTM language model, written in TensorFlow/Keras and trained on *The Adventures of Sherlock Holmes* by Arthur Conan Doyle. Give it a few words and it predicts the next one. Run it in a loop and it generates a continuation one word at a time.

## Dataset

- Full text of *The Adventures of Sherlock Holmes* (public domain), embedded in the notebook
- Word-level tokenizer (`keras.preprocessing.text.Tokenizer`): **8,199-word vocabulary**
- **96,314 training examples**, built as n-gram prefixes of each line:
  `"the"` → `"adventures"`, `"the adventures"` → `"of"`, `"the adventures of"` → `"sherlock"`, …
- Sequences are pre-padded to the longest line (18 tokens). The last token is the target and the rest are the input.

## Model

```
input (17 word ids)
   │
Embedding(8200 → 100)
   │
LSTM(150)
   │
Dense(8200, softmax) ──► probability of every word in the vocabulary
```

| | |
|---|---|
| Parameters | 2.21 M |
| Loss | Categorical cross-entropy (one-hot targets) |
| Optimizer | Adam |
| Training | ~30 epochs on a Colab GPU; training accuracy reached **~77%** |

## Generating text

```python
text = "someone"
for _ in range(10):
    seq = tokenizer.texts_to_sequences([text])[0]
    seq = pad_sequences([seq], maxlen=max_len, padding="pre")
    next_id = np.argmax(model.predict(seq))
    text += " " + tokenizer.index_word[next_id]
print(text)
```

## Run it

Open `Next_word_predictor.ipynb` in Google Colab with a GPU runtime and run all cells. Or run it locally:

```bash
git clone https://github.com/Karna2006/Next_word_predictor.git
cd Next_word_predictor
pip install tensorflow numpy pandas matplotlib seaborn jupyter
jupyter notebook Next_word_predictor.ipynb
```

## Limitations and next steps

- Accuracy is measured on the training data only. There is no held-out validation split yet, so the model will overfit a single book.
- Greedy `argmax` decoding repeats itself. Temperature or top-k sampling would give more varied text.
- Ideas: add a validation split with early stopping, stack a second LSTM layer or switch to a GRU, and compare against a small Transformer (see [Built-my-own-GPT](https://github.com/Karna2006/Built-my-own-GPT)).
