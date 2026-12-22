"""
Tiny GPT From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_char_vocab
def build_char_vocab(text):
    # TODO: return a dict mapping each unique character in text to an integer id in sorted order
    chars = sorted(set(text))
    dict_char = dict()
    for i,char in enumerate(chars):
        dict_char[char] = i

    return dict_char

# Step 2 - build_id_to_char
def build_id_to_char(char_to_id):
    # TODO: invert the char->id dict into an id->char dict for decoding
    id_to_char = dict()
    for char,i in char_to_id.items():
        id_to_char[i] = char
    return id_to_char

# Step 3 - encode_text
import numpy as np

def encode_text(text, char_to_id):
    # TODO: convert the string into a 1D int64 numpy array of token ids using char_to_id
    ids = []
    for char in text:
        ids.append(char_to_id[char])

    return np.array(ids,dtype = np.int64)

# Step 4 - decode_ids
def decode_ids(ids, id_to_char):
    # TODO: convert a sequence of integer token ids back into the original string
    text = ''
    for id in ids:
        text = text+(id_to_char[id])
    
    return text

# Step 5 - make_batches
import numpy as np

def make_batches(data, batch_size, block_size, rng):
    # TODO: sample batch_size random windows of length block_size from data and return (x, y) where y is x shifted by one.
    X, Y = [], []
    for size in range(batch_size):
        i = rng.integers(0,len(data)- block_size)
        x = data[i:i+block_size]
        y = data[i+1:i+block_size+1]
        X.append(x)
        Y.append(y)

    return np.stack(X), np.stack(Y)

# Step 6 - token_embedding_lookup
def token_embedding_lookup(token_ids, embedding_table):
    # TODO: return embedding vectors for each token id, output shape (B, T, d_model)
    token_embeddings = []

    for token_id in token_ids:
        token_embeddings.append(embedding_table[token_id])

    return np.array(token_embeddings)

# Step 7 - add_positional_embeddings
import numpy as np

def add_positional_embeddings(token_embeds, pos_embedding_table):
    # TODO: add learned positional embeddings (sliced to length T) to token embeddings
    B, T, D = token_embeds.shape
    pos_embeds = pos_embedding_table[:T]
    learned_pos_embs = token_embeds + pos_embeds

    return learned_pos_embs

# Step 8 - linear_projection
import numpy as np

def linear_projection(x, weight, bias):
    # TODO: apply a generic dense linear projection x @ weight + bias (bias may be None)
    if bias is None:
        return x @ weight 
    else:
        return x @ weight + bias

# Step 9 - compute_attention_scores
def compute_attention_scores(q, k):
    # TODO: return raw attention scores Q @ K^T over the last two dims, shape (..., T, T)
    return q @ k.swapaxes(-1,-2)

# Step 10 - scale_attention_scores
import numpy as np

def scale_attention_scores(scores, head_dim):
    # TODO: rescale raw attention scores by 1/sqrt(head_dim) for stable softmax
    return scores/head_dim**0.5

# Step 11 - apply_causal_mask
import numpy as np

def apply_causal_mask(scores):
    # TODO: build an upper-triangular causal mask and fill future positions in scores with -inf
    T = scores.shape[-1]
    mask = np.triu(np.full((T,T),-np.inf), k = 1)
    applied_scores = scores + mask
    return applied_scores

# Step 12 - softmax_attention_weights
import numpy as np

def softmax_attention_weights(masked_scores): #B,H,T,T
    # TODO: apply a numerically stable softmax over the last axis of masked_scores
    max_scores = np.max(masked_scores,axis = -1, keepdims = True) #B,H,T,1
    numerator = np.exp(masked_scores-max_scores)
    denominator = np.sum(numerator,axis = -1, keepdims = True)

    return numerator/denominator

# Step 13 - attention_context
import numpy as np

def attention_context(attn_weights, v):
    # TODO: multiply attention weights by the value tensor to produce per-token context vectors
    head_output = attn_weights @ v
    return head_output

# Step 14 - split_heads
import numpy as np

def split_heads(x, num_heads):
    """Reshape (B, T, d_model) into (B, num_heads, T, head_dim)."""
    # TODO: split the last axis into (num_heads, head_dim) and move heads in front of T
    B,T, d_model = x.shape
    H = num_heads
    head_dim = d_model // num_heads
    x = x.reshape(B,T,H,head_dim)
    x = x.swapaxes(-2,-3)
    return x

# Step 15 - merge_heads
import numpy as np

def merge_heads(x):
    # TODO: merge (B, num_heads, T, head_dim) back into (B, T, num_heads * head_dim)
    B, num_heads, T, head_dim = x.shape
    x = x.swapaxes(-2,-3)
    x = x.reshape(B,T,num_heads * head_dim)

    return x

# Step 16 - project_qkv
def project_qkv(x, w_q, b_q, w_k, b_k, w_v, b_v):
    # TODO: project x into separate query, key, and value tensors via three linear projections.
    if b_q is not None:

        q = x @ w_q + b_q
    else:
        q = x @ w_q
    if b_k is not None:

        k = x @ w_k + b_k
    else:
        k = x @ w_k

    if b_v is not None:

        v = x @ w_v + b_v
    else:
        v = x @ w_v

    return q, k, v

# Step 17 - multi_head_scaled_dot_product_attention
import numpy as np

def multi_head_scaled_dot_product_attention(q, k, v, num_heads):
    """Run masked scaled dot-product attention in parallel across num_heads.

    q, k, v: arrays of shape (B, T, d_model).
    Returns: per-head context of shape (B, num_heads, T, head_dim).
    """
    # TODO: split heads, compute scaled masked softmax attention, return context
    B,T, D = q.shape
    q = split_heads(q, num_heads) # B, H, T, d_model
    k = split_heads(k, num_heads) # B, H, T, d_model
    v = split_heads(v, num_heads) # B, H, T, d_model
    d_model = q.shape[-1]
    scores = compute_attention_scores(q,k)
    scaled_scores = scale_attention_scores(scores,d_model)
    masked_scores = apply_causal_mask(scaled_scores)
    attn_weights = softmax_attention_weights(masked_scores)
    head_outputs = attention_context(attn_weights, v) # B, H, T, d_heads
    return head_outputs

# Step 18 - merge_and_output_project
import numpy as np

def merge_and_output_project(head_context, w_o, b_o):
    # TODO: merge the per-head context tensors and apply the output linear projection.
    B, H, T, h_dims = head_context.shape
    merged_heads = merge_heads(head_context)
    merged_output = linear_projection(merged_heads, w_o, b_o)
    return merged_output

# Step 19 - masked_multi_head_self_attention
def masked_multi_head_self_attention(x, params, num_heads):
    # TODO: assemble QKV projection, multi-head causal attention, and output projection.
    q, k, v = project_qkv(x, params['w_q'], params['b_q'],
                            params['w_k'], params['b_k'],
                            params['w_v'], params['b_v'])

    B, T, D = q.shape
    head_outputs = multi_head_scaled_dot_product_attention(q, k, v, num_heads)
    merged_outputs = merge_and_output_project(head_outputs, params['w_o'], params['b_o'])

    return merged_outputs

# Step 20 - gelu_activation
import numpy as np

def gelu_activation(x):
    return 0.5 * x * (
        1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3))
    )

# Step 21 - ffn_first_layer
import numpy as np

def ffn_first_layer(x, w1, b1):
    # TODO: project x up to d_ff with (w1, b1) and apply the nonlinearity
    linear = linear_projection(x, w1, b1)
    non_linear = gelu_activation(linear)

    return non_linear

# Step 22 - ffn_second_layer
import numpy as np

def ffn_second_layer(h, w2, b2):
    # TODO: project hidden activations back to the model dimension via a linear map
    return linear_projection(h, w2, b2)

# Step 23 - position_wise_feed_forward
import numpy as np

def position_wise_feed_forward(x, params):
    # TODO: assemble the two-layer position-wise feed-forward network using params
    h1 = ffn_first_layer(x, params['w1'], params['b1'])
    h2 = ffn_second_layer(h1, params['w2'], params['b2'])

    return h2

# Step 24 - layernorm_stats
def layernorm_stats(x, eps=1e-5):
    # TODO: compute per-token mean and variance along the last axis of x
    mean = np.mean(x, axis = -1, keepdims = True)
    var = np.var(x, axis = -1, keepdims = True)

    return mean, var

# Step 25 - layer_norm
def layer_norm(x, gamma, beta, eps=1e-5):
    # TODO: normalize x along the last axis using layernorm_stats then scale and shift with gamma and beta
    mean, var = layernorm_stats(x)
    x = gamma * (x-mean)/np.sqrt(var+eps) + beta
    return x

# Step 26 - pre_norm_residual_sublayer
import numpy as np

def pre_norm_residual_sublayer(x, gamma, beta, sublayer_fn):
    # TODO: apply pre-norm residual pattern: x + sublayer_fn(layer_norm(x))
    return x + sublayer_fn(layer_norm(x, gamma, beta))

# Step 27 - transformer_block
def transformer_block(x, params, num_heads):
    """One transformer block: pre-norm attention sublayer then pre-norm FFN sublayer."""
    # TODO: apply the pre-norm residual sublayer for attention, then for the FFN, and return it
    layer_norm1 = layer_norm(x, params['ln1_gamma'], params['ln1_beta'])
    masked_attention_output = masked_multi_head_self_attention(layer_norm1, params['attn'], num_heads)
    h = x + masked_attention_output
    layer_norm2 = layer_norm(h, params['ln2_gamma'], params['ln2_beta'])
    pre_output = position_wise_feed_forward(layer_norm2, params['ffn'])
    output = pre_output + h

    return output

# Step 28 - gpt_backbone
def gpt_backbone(x, blocks_params, num_heads):
    # TODO: run x through each transformer block in blocks_params sequentially and return the final tensor.
    for block in blocks_params:
        x = transformer_block(x, block, num_heads)

    return x

# Step 29 - project_to_vocab_logits
import numpy as np

def project_to_vocab_logits(hidden_states, w_out, b_out):
    # TODO: project (B, T, d_model) hidden states to (B, T, vocab_size) logits
    return linear_projection(hidden_states, w_out,b_out)

# Step 30 - gpt_forward
def gpt_forward(token_ids, params, num_heads):
    # TODO: Run the full GPT forward pass to produce next-token logits of shape (B, T, vocab_size).
    token_embs = token_embedding_lookup(token_ids, params['token_embedding'])
    x = add_positional_embeddings(token_embs,params['pos_embedding'])
    x = gpt_backbone(x, params['blocks'], num_heads)
    x = layer_norm(x, params['ln_f_gamma'], params['ln_f_beta'])
    x = project_to_vocab_logits(x, params['w_out'], params['b_out'])    

    return x

# Step 31 - cross_entropy_language_modeling_loss
def cross_entropy_language_modeling_loss(logits, targets):
    # TODO: compute the mean cross-entropy loss over all (batch, seq) positions.
    B, T, V = logits.shape

    z = logits - np.max(logits, axis = -1, keepdims = True)
    softmaxed = np.exp(z)/np.sum(np.exp(z), axis = -1, keepdims = True)
    log_softmaxed = np.log(softmaxed)

    # Extract correct token
    correct = np.take_along_axis(
        log_softmaxed, targets[..., None], axis=-1
    )  # (B, T, 1)

    loss = -np.mean(correct)

    return loss

# Step 32 - init_gpt_parameters
def init_gpt_parameters(vocab_size, max_seq_len, d_model, num_heads, d_ff, num_layers, seed=0):
    # TODO: build a nested dict of all trainable GPT arrays (embeddings, blocks, final norm, head).
    rng = np.random.default_rng(seed) #seed of random generator
    def init_weights(*shape):
        return rng.normal(0,0.02, size = shape)

    params = {
        "token_embedding": init_weights(vocab_size, d_model),
        "positional_embedding": init_weights(max_seq_len, d_model),
        "blocks":[],
        "ln_f_gamma": np.ones(d_model),
        "ln_f_beta": np.zeros(d_model),
        "w_out": init_weights(d_model, vocab_size),
        "b_out": np.zeros(vocab_size)

    }
    for _ in range(num_layers):
        block = {
            "ln1_gamma": np.ones(d_model),
            "ln1_beta": np.zeros(d_model),
            "attn": {
            "w_q": init_weights(d_model, d_model),
            "w_k": init_weights(d_model, d_model),
            "w_v": init_weights(d_model, d_model),
            "w_o": init_weights(d_model, d_model),
            "b_q": np.zeros(d_model),
            "b_k": np.zeros(d_model),
            "b_v": np.zeros(d_model),
            "b_o": np.zeros(d_model)
            },
            "ln2_gamma": np.ones(d_model),
            "ln2_beta": np.zeros(d_model),
            "ffn": {
            "w1": init_weights(d_model, d_ff),
            "b1": np.zeros(d_ff),
            "w2": init_weights(d_ff, d_model),
            "b2": np.zeros(d_model)
        }
        }
        params['blocks'].append(block)
    return params

# Step 33 - collect_parameters
def collect_parameters(params):
    plist = []

    # 1. Embeddings
    plist.append(params["token_embedding"])
    plist.append(params["positional_embedding"])

    # 2. Transformer blocks
    for block in params["blocks"]:
        for value in block.values():
            if isinstance(value, dict):
                plist.extend(value.values())
            else:
                plist.append(value)

    # 3. Final LayerNorm
    plist.append(params["ln_f_gamma"])
    plist.append(params["ln_f_beta"])

    # 4. Output projection
    plist.append(params["w_out"])
    plist.append(params["b_out"])

    return plist

