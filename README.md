# Word Embeddings & Self-Attention from Scratch

## Description

This project implements the core mechanics of self-attention and multi-head attention from scratch in raw PyTorch, without relying on any pre-built transformer or attention modules. A short sample sentence is tokenized at the word level, mapped to integer indices, and passed through a learned embedding layer to produce dense vector representations. From there, the project manually builds the query, key, and value projections, computes scaled dot-product attention scores, applies softmax to obtain attention weights, and derives context vectors. The single-head implementation is then extended into a multi-head setup by stacking independent query, key, and value weight matrices.

This project was built as part of a personal machine learning portfolio, following a theory-then-practice approach: learning transformer and attention theory through resources such as the Illustrated Transformer, 3Blue1Brown's attention video, and Hugging Face's NLP course, then implementing the mechanism directly in PyTorch to build a working understanding of how attention operates internally.

## Requirements

- Python 3.12
- torch

Install all requirements with:

```
pip install torch
```

## Topics Learned

- Building a word-to-index and index-to-word vocabulary mapping from a raw sentence
- Converting a sentence into an integer tensor for use as embedding layer input
- Using `torch.nn.Embedding` as a lookup table to generate dense vector representations of tokens
- Manually implementing query, key, and value linear projections using `torch.nn.Parameter`
- Computing scaled dot-product attention scores
- Applying softmax to convert raw attention scores into normalized attention weights
- Computing context vectors as a weighted sum of value vectors
- Extending single-head attention into multi-head attention by stacking per-head weight matrices along a new head dimension
- Using `torch.bmm` (batched matrix multiplication) and tensor permutation to compute keys and values across multiple heads in parallel

## Challenges

- **Indexing conventions**: Translating attention notation from papers/tutorials (which use 1-indexed subscripts, e.g. `x_2') into Python's 0-indexed tensors required care to avoid off-by-one errors when selecting specific tokens, queries, or keys.
- **Shape mismatches in matrix multiplication**: Several early errors came from passing an integer or a wrong-dimension tensor (e.g. `embedding_dim` instead of an actual embedding vector) into `matmul`, which highlighted the importance of tracking tensor shapes at every step.
- **Scaling from single-head to multi-head**: Extending the single query/key/value weight matrices into a stacked multi-head version required understanding how to add a head dimension (`h`) and use `torch.bmm` with repeated/permuted inputs, rather than looping over heads individually.

## How to Run

1. Clone or download this repository.
2. Install the required libraries (see Requirements above).
3. Run the script:

```
python attention.py
```