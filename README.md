# Next_word_predictor
# Next Word Predictor 🧠🔮 LSTM Char-RNN

**Character-level LSTM** for next-word prediction on **Sherlock Holmes** corpus (~1M chars, 8k+ vocab). Generates coherent text continuations. Educational RNN masterpiece!

## 📖 **Dataset**
**Sherlock Holmes Adventures*:(Arthur Conan Doyle):

- **Chars**: ~886k
- **Vocab**: 8,199 unique characters
- **Sequences**: Input → Next char prediction

## 🏗️ **Model Architecture**

```mermaid
graph LR
    A[Text: 886k chars] --> B[Tokenizer: 8199 vocab]
    B --> C[Sequences: input[1:n] → target[n+1]]
    C --> D[LSTM Layers]
    D --> E[Dense: 8199 softmax]
    E --> F[Next Char Prob]
```
## Model Space
Vocab Size: 8199
Max Sequence Length: Variable (dynamic)
LSTM: Multi-layer stacked
Output: Softmax over 8199 chars
Loss: Categorical Crossentropy
Optimizer: Adam

## **Implementation Pipeline**
# 1. Data Prep
tokenizer = Tokenizer(char_level=True)
tokenizer.fit_on_texts(text)
total_words = len(tokenizer.word_index) + 1  # 8199

# 2. Sequence Generation
input_sequences = []
for sentence in text.split('\n'):
    tokenized = tokenizer.texts_to_sequences([sentence])
    for i in range(1, len(tokenized)):
        input_sequences.append(tokenized[i-1:i+1])

# 3. Training (LSTM → Dense)
model.add(Embedding(total_words, 64))
model.add(LSTM(150, return_sequences=True))
model.add(LSTM(150))
model.add(Dense(total_words, activation='softmax'))

## **Sample Predictions**
Input: "text someone"
Predicted: "text someone is"
Input: "Sherlock Holmes"
Predicted: "Sherlock Holmes sat silent"

## **Generation Loop**
def generate_text(model, tokenizer, text, num_words=10):
    for _ in range(num_words):
        token_text = tokenizer.texts_to_sequences([text])
        padded = pad_sequences([token_text], maxlen=maxlen, padding='pre')
        pos = np.argmax(model.predict(padded))
        for word, index in tokenizer.word_index.items():
            if index == pos:
                text = text + " " + word
                break
    return text

## **Quick Start**
git clone https://github.com/yourusername/next-word-predictor.git
cd next-word-predictor

pip install tensorflow keras numpy matplotlib

# GPU: Colab recommended
jupyter notebook Next_word_predictor.ipynb

## Notebook Structure
Next_word_predictor.ipynb
├── 📖 1. Sherlock Holmes Corpus Loading
├── 🔤 2. Char-Level Tokenization (8199 vocab)
├── 📊 3. Sequence Generation (input→target)
├── 🏗️  4. LSTM Model Architecture
├── 🎓 5. Training & Validation
├── 🔮 6. Text Generation Demo
└── 📈 7. Predictions & Evaluation
