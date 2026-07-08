import torch
import torch.nn as nn
from torch.nn import functional as F
import os

# ==========================
# Hyperparameters
# ==========================

batch_size = 64
block_size = 256

max_iters = 10000
eval_interval = 500

learning_rate = 3e-4

device = 'cuda' if torch.cuda.is_available() else 'cpu'

eval_iters = 200

n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2

torch.manual_seed(1337)

# ==========================
# Load Dataset
# ==========================

with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

print(f"Dataset contains {len(text):,} characters")

# ==========================
# Build Character Vocabulary
# ==========================

chars = sorted(list(set(text)))
vocab_size = len(chars)

print(f"Vocabulary Size: {vocab_size}")
print(chars)

# ==========================
# Character Encoding
# ==========================

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# ==========================
# Encode Entire Dataset
# ==========================

data = torch.tensor(encode(text), dtype=torch.long)

print(data.shape)
print(data[:100])

# ==========================
# Train / Validation Split
# ==========================

n = int(0.9 * len(data))

train_data = data[:n]
val_data = data[n:]

print(f"Training Characters : {len(train_data):,}")
print(f"Validation Characters: {len(val_data):,}")

# ==========================
# Batch Generation
# ==========================

def get_batch(split):
    """
    Generate a batch of input-target pairs.

    Args:
        split (str): 'train' or 'val'

    Returns:
        x : Input tensor of shape (batch_size, block_size)
        y : Target tensor of shape (batch_size, block_size)
    """

    # Select the appropriate dataset
    data = train_data if split == "train" else val_data

    # Random starting positions
    ix = torch.randint(len(data) - block_size, (batch_size,))

    # Create input sequences
    x = torch.stack([data[i : i + block_size] for i in ix])

    # Create target sequences (shifted by one character)
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])

    # Move tensors to GPU (if available)
    x = x.to(device)
    y = y.to(device)

    return x, y


# ==========================
# Estimate Loss
# ==========================

@torch.no_grad()
def estimate_loss():
    """
    Estimate average training and validation loss.

    Returns:
        Dictionary containing average train and validation loss.
    """

    out = {}

    # Switch model to evaluation mode
    model.eval()

    for split in ["train", "val"]:

        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):

            X, Y = get_batch(split)

            logits, loss = model(X, Y)

            losses[k] = loss.item()

        out[split] = losses.mean()

    # Switch back to training mode
    model.train()

    return out


# ==========================
# Single Self-Attention Head
# ==========================

class Head(nn.Module):
    """
    One head of masked self-attention.
    """

    def __init__(self, head_size):
        super().__init__()

        # Linear projections to obtain Keys, Queries and Values
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # Lower triangular matrix for causal masking
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        B, T, C = x.shape

        # Compute Key and Query vectors
        k = self.key(x)
        q = self.query(x)

        # Attention scores
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)

        # Apply causal mask
        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        # Convert scores into probabilities
        wei = F.softmax(wei, dim=-1)

        wei = self.dropout(wei)

        # Compute Value vectors
        v = self.value(x)

        # Weighted aggregation
        out = wei @ v

        return out
    

# ==========================
# Multi-Head Attention
# ==========================

class MultiHeadAttention(nn.Module):
    """
    Multiple self-attention heads running in parallel.
    """

    def __init__(self, num_heads, head_size):
        super().__init__()

        # Create multiple attention heads
        self.heads = nn.ModuleList(
            [Head(head_size) for _ in range(num_heads)]
        )

        # Linear layer to combine all heads
        self.proj = nn.Linear(head_size * num_heads, n_embd)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        # Run every head independently
        out = torch.cat([head(x) for head in self.heads], dim=-1)

        # Project back to embedding dimension
        out = self.proj(out)

        out = self.dropout(out)

        return out
    


# ==========================
# Feed Forward Network
# ==========================

class FeedForward(nn.Module):
    """
    Position-wise Feed Forward Network.
    Applied independently to every token.
    """

    def __init__(self, n_embd):
        super().__init__()

        self.net = nn.Sequential(

            # Expand embedding dimension
            nn.Linear(n_embd, 4 * n_embd),

            # Non-linearity
            nn.ReLU(),

            # Project back
            nn.Linear(4 * n_embd, n_embd),

            # Regularization
            nn.Dropout(dropout)

        )

    def forward(self, x):
        return self.net(x)
    


# ==========================
# Transformer Block
# ==========================

class Block(nn.Module):
    """
    A Transformer Block consisting of:
    1. Multi-Head Self Attention
    2. Feed Forward Network
    """

    def __init__(self, n_embd, n_head):
        super().__init__()

        # Dimension of each attention head
        head_size = n_embd // n_head

        # Multi-head self-attention
        self.sa = MultiHeadAttention(n_head, head_size)

        # Feed-forward network
        self.ffwd = FeedForward(n_embd)

        # Layer Normalization
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        # Multi-head attention with residual connection
        x = x + self.sa(self.ln1(x))

        # Feed-forward network with residual connection
        x = x + self.ffwd(self.ln2(x))

        return x
    


# ==========================
# GPT Language Model
# ==========================

class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()

        # Token Embedding
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)

        # Positional Embedding
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

        # Stack of Transformer Blocks
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head) for _ in range(n_layer)]
        )

        # Final Layer Normalization
        self.ln_f = nn.LayerNorm(n_embd)

        # Language Modeling Head
        self.lm_head = nn.Linear(n_embd, vocab_size)

        # Initialize model weights
        self.apply(self._init_weights)


    def _init_weights(self, module):

        if isinstance(module, nn.Linear):

            torch.nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            torch.nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    
    def forward(self, idx, targets=None):

        # Batch size and sequence length
        B, T = idx.shape

        # Token embeddings
        tok_emb = self.token_embedding_table(idx)

        # Positional embeddings
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=device)
        )

        # Combine token and positional information
        x = tok_emb + pos_emb

        # Transformer blocks
        x = self.blocks(x)

        # Final layer normalization
        x = self.ln_f(x)

        # Predict next-character logits
        logits = self.lm_head(x)

        # Compute loss during training
        if targets is None:
            loss = None
        else:

            B, T, C = logits.shape

            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss
    

    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            # Keep only the latest context
            idx_cond = idx[:, -block_size:]

            # Predict next character
            logits, loss = self(idx_cond)

            # Use only the last character prediction
            logits = logits[:, -1, :]

            # Convert logits to probabilities
            probs = F.softmax(logits, dim=-1)

            # Sample next character
            idx_next = torch.multinomial(
                probs,
                num_samples=1
            )

            # Append prediction
            idx = torch.cat(
                (idx, idx_next),
                dim=1
            )

        return idx
    



# ==========================
# Create Model
# ==========================

model = GPTLanguageModel()

model = model.to(device)

print("=" * 60)
print(f"Running on : {device}")

if device == "cuda":
    print(f"GPU : {torch.cuda.get_device_name(0)}")

print(f"Model Parameters : {sum(p.numel() for p in model.parameters()) / 1e6:.2f} Million")
print("=" * 60)


# ==========================
# Optimizer
# ==========================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)


# ==========================
# Training Loop
# ==========================

print("\nStarting Training...\n")

for iteration in range(max_iters):

    # Evaluate periodically
    if iteration % eval_interval == 0 or iteration == max_iters - 1:

        losses = estimate_loss()

        print(
            f"Step {iteration:5d} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Validation Loss: {losses['val']:.4f}"
        )

    # Sample a batch
    xb, yb = get_batch("train")

    # Forward pass
    logits, loss = model(xb, yb)

    # Backpropagation
    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()


# ==========================
# Save Model
# ==========================


os.makedirs("checkpoints", exist_ok=True)

checkpoint_path = "checkpoints/gpt_sherlock.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "stoi": stoi,
        "itos": itos,
        "vocab_size": vocab_size
    },
    checkpoint_path
)

print(f"\nModel saved to:\n{checkpoint_path}")


# ==========================
# Generate Text
# ==========================

print("\nGenerating Sherlock Holmes style text...\n")

# Evaluation mode
model.eval()

# Empty prompt
context = torch.zeros((1, 1), dtype=torch.long, device=device)

# Disable gradient computation
with torch.no_grad():

    generated_text = decode(
        model.generate(
            context,
            max_new_tokens=2500
        )[0].tolist()
    )

print(generated_text)

# ==========================
# Save Generated Text
# ==========================

os.makedirs("outputs", exist_ok=True)

output_file = "outputs/generated_text.txt"

with open(output_file, "w", encoding="utf-8") as f:
    f.write(generated_text)

print(f"\nGenerated text saved to:\n{output_file}")

