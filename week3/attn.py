import numpy as np


d_feat = 64
num_heads = 8
d_k = d_feat // num_heads

W_q = np.random.randn(d_feat, d_feat)
W_k = np.random.randn(d_feat, d_feat)
W_v = np.random.randn(d_feat, d_feat)
W_o = np.random.randn(d_feat, d_feat)

def softmax(x: np.ndarray, axis=-1):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    sum_exp_x = np.sum(exp_x, axis=axis, keepdims=True)
    return exp_x / sum_exp_x

def scaled_dot_product_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, mask=None):
    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(d_k)
    if mask is not None:
        scores = np.where(mask == 0, -1e9, scores)
    weights = softmax(scores, axis=-1)
    output = weights @ v
    return output

def multi_head_attention(x):
    # x shape: (batch_size, seq_len, d_feat)
    q = x @ W_q
    k = x @ W_k
    v = x @ W_v
    
    q = q.reshape(q.shape[0], q.shape[1], num_heads, d_k).transpose(0, 2, 1, 3)
    k = k.reshape(k.shape[0], k.shape[1], num_heads, d_k).transpose(0, 2, 1, 3)
    v = v.reshape(v.shape[0], v.shape[1], num_heads, d_k).transpose(0, 2, 1, 3)
    
    lower_triangular_mask = np.tril(np.ones((x.shape[1], x.shape[1])))
    attn_output = scaled_dot_product_attention(q, k, v, mask=lower_triangular_mask)
    output = attn_output.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[1], d_feat)
    output = output @ W_o
    return output

if __name__ == "__main__":
    batch_size = 2
    seq_len = 10
    x = np.random.randn(batch_size, seq_len, d_feat)
    result = multi_head_attention(x)
    print("Output shape:", result.shape)
    print("Output:", result)
