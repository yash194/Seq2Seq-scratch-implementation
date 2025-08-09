# **English-to-German Translation with Seq2Seq Model**

This project implements a **sequence-to-sequence (Seq2Seq)** model for translating **English** sentences to **German** using **PyTorch**, **Word2Vec** embeddings, and the **Multi30k** dataset. The model uses an **encoder-decoder** architecture with **LSTM** layers and **Word2Vec** embeddings for both languages.

## **Project Overview**

The pipeline includes:

1. **Data Loading**: Loads the **Multi30k** dataset from **Hugging Face**, with **English** as the source and **German** as the target language, adding `<start>` and `<end>` tokens to German sentences.
2. **Preprocessing**: Tokenizes sentences using **NLTK** and trains **Word2Vec** models for word embeddings.
3. **Model Architecture**: A **Seq2Seq** model with **LSTM**-based encoder and decoder, leveraging pre-trained **Word2Vec** embeddings.
4. **Training**: Optimizes the model using **Adam** optimizer and **Cross-Entropy Loss**.
5. **Inference**: Translates new **English** sentences to **German** using the trained model.

## **Dataset**

The **Multi30k** dataset contains **30,000** parallel **English-German** sentences. For this project, a subset of **300 sentences** is used for faster training:

```python
ds = load_dataset("bentrevett/multi30k")
df = pd.DataFrame({
    'English': [ds['train'][i]['en'] for i in range(ds['train'].num_rows)],
    'German': ['start ' + ds['train'][i]['de'] + ' end' for i in range(ds['train'].num_rows)]
})
df = df.sample(300, random_state=42).sort_index()
```

## **Word2Vec Embeddings**

**Word2Vec** models are trained for both languages to convert words into **100-dimensional** vectors:

```python
english_w2v = gensim.models.Word2Vec(df['English'], window=10, min_count=1, vector_size=100)
german_w2v = gensim.models.Word2Vec(df['German'], window=10, min_count=1, vector_size=100)
```

These embeddings capture **semantic relationships**, enabling the model to process words as numerical vectors.

## **Seq2Seq Model**

The model consists of an **encoder** and **decoder**, both using **LSTM** layers. The **encoder** processes the source sentence to produce **context vectors** (hidden and cell states), which the **decoder** uses to generate the target sentence.

### **Encoder**

The **encoder** takes embedded **English** sentences and outputs **hidden** and **cell** states:

```python
class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)

    def forward(self, x):
        _, (hidden, cell) = self.lstm(x)
        return hidden, cell
```

### **Decoder**

The **decoder** generates **German** words one at a time, using **teacher forcing** with a probability of **0.5**:

```python
class Decoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, vocab_size):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden, cell):
        output, (hidden, cell) = self.lstm(x, (hidden, cell))
        prediction = self.fc_out(output)
        return prediction, hidden, cell
```

### **Seq2Seq**

The **Seq2Seq** model combines the **encoder** and **decoder**, using **German Word2Vec** embeddings during decoding:

```python
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, german_w2v_model, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.german_w2v = german_w2v_model
        self.device = device
```

## **Training**

The model is trained for **10 epochs** with **Adam** optimizer and **Cross-Entropy Loss**, reshaping outputs and targets to compute the loss:

**Loss Function**:

\[
\text{Loss} = -\frac{1}{N} \sum_{i=1}^{N} \log P(y_i | x_i, \theta)
\]

Where:
- \( N \): Total number of target tokens (excluding `<start>`).
- \( P(y_i | x_i, \theta) \): Predicted probability of the correct target word \( y_i \).
- \( \theta \): Model parameters.

```python
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for src_emb, trg_emb, trg_idx in train_loader:
        src_emb, trg_emb, trg_idx = src_emb.to(device), trg_emb.to(device), trg_idx.to(device)
        optimizer.zero_grad()
        outputs = model(src_emb, trg_emb)
        outputs_flat = outputs[:, 1:, :].reshape(-1, output_dim)
        trg_idx_flat = trg_idx[:, 1:].reshape(-1)
        loss = criterion(outputs_flat, trg_idx_flat)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
```

## **Inference**

The `predict_german` function translates **English** sentences to **German** by:

1. **Tokenizing** and **embedding** the input.
2. **Encoding** the input to get **context vectors**.
3. **Decoding** word-by-word until `<end>` or a maximum length is reached.

**Example Usage**:

```python
english_sentence = "a man in a blue shirt is running"
predicted_german = predict_german(english_sentence, model, english_w2v, german_w2v, eng_vocab, german_vocab, inv_german_vocab, device)
print(f"English Input: {english_sentence}")
print(f"Predicted German: {predicted_german}")
```

## **Limitations**

- **Batch Size**: Currently supports `batch_size=1` due to variable-length sequences. A custom `collate_fn` is needed for batch processing.
- **Vocabulary**: Out-of-vocabulary words are not handled during inference.
- **Dataset Size**: Uses only **300 sentences** for demonstration, limiting model performance.

## **Future Improvements**

- Implement **padding** and a custom `collate_fn` for batch processing.
- Handle **out-of-vocabulary** words using a default embedding or **subword tokenization**.
- Increase **dataset size** and **training epochs** for better accuracy.
- Add **attention mechanisms** to improve translation quality.

## **Requirements**

```bash
pip install torch pandas numpy nltk gensim datasets
```

Download **NLTK** data:

```python
nltk.download('punkt_tab')
```

## **Usage**

1. **Clone** the repository.
2. **Install** dependencies.
3. **Run** the training script.
4. Use the `predict_german` function for translations.

For detailed code, see the main script in the repository.