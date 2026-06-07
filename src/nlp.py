import pandas as pd
import numpy as np

# Remove missing or empty comments
df_bert = merged_df.dropna(subset=['comment']).copy()
df_bert = df_bert[df_bert['comment'].str.strip() != ""]

# Create clear binary classes (1-2 = Negative, 4-5 = Positive)
def get_binary_label(rating):
    if pd.isna(rating) or rating == 3.0:
        return None
    return 1 if rating >= 4.0 else 0

df_bert['label'] = df_bert['rating'].apply(get_binary_label)
train_df = df_bert.dropna(subset=['label']).copy()

# Ensure labels are integers
train_df['label'] = train_df['label'].astype(int)
# Create clear binary classes (1-2 = Negative, 4-5 = Positive)
def get_binary_label(rating):
    if pd.isna(rating) or rating == 3.0:
        return None
    return 1 if rating >= 4.0 else 0

df_bert['label'] = df_bert['rating'].apply(get_binary_label)
train_df = df_bert.dropna(subset=['label']).copy()

# Ensure labels are integers
train_df['label'] = train_df['label'].astype(int)
from sklearn.model_selection import train_test_split

X_train, X_val, y_train, y_val = train_test_split(
    train_df['comment'].tolist(), 
    train_df['label'].tolist(), 
    test_size=0.2, 
    stratify=train_df['label'], 
    random_state=42
)
import torch
from transformers import AutoTokenizer

# Load the tokenizer
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Tokenize text inputs
train_encodings = tokenizer(X_train, truncation=True, padding=True, max_length=128)
val_encodings = tokenizer(X_val, truncation=True, padding=True, max_length=128)

# Convert into a PyTorch Dataset class
class DeliveryDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = DeliveryDataset(train_encodings, y_train)
val_dataset = DeliveryDataset(val_encodings, y_val)
from sklearn.metrics import precision_recall_fscore_score, accuracy_score

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_score(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments

# Load Pre-trained model with 2 output labels (0 and 1)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

# Define Training parameters
training_args = TrainingArguments(
    output_dir='./results',          # output directory
    num_train_epochs=2,              # 2 epochs is usually enough to fine-tune BERT
    per_device_train_batch_size=16,  # decrease to 8 if you hit memory errors (OOM)
    per_device_eval_batch_size=64,   
    warmup_steps=500,                
    weight_decay=0.01,               
    logging_dir='./logs',            
    logging_steps=100,
    evaluation_strategy="epoch",     # evaluate performance after every epoch
    save_strategy="epoch",
    load_best_model_at_end=True
)

# Initialize Trainer
trainer = Trainer(
    model=model,                         
    args=training_args,                  
    train_dataset=train_dataset,         
    eval_dataset=val_dataset,            
    compute_metrics=compute_metrics,     
)

# Start Fine-Tuning (this might take a few minutes depending on your hardware/GPU)
trainer.train()
from transformers import pipeline

# Wrap your trained model into a user-friendly pipeline
nlp_sentiment = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer, device=0 if torch.cuda.is_available() else -1)

# Extract rows with missing ratings but existing comments
unrated_comments = df_bert[df_bert['rating'].isna()]['comment'].tolist()

# Run predictions
predictions = nlp_sentiment(unrated_comments[:5]) # testing on the first 5 entries
print(predictions)