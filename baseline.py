
import argparse

import torch
import torch.nn.functional as F


def hard_negative_mining(queries, candidates, query_labels, candidate_labels, k):
    # similarity scores between every query and candidate
    similarities = queries @ candidates.T  # shape (B, N)

    # mask out candidates with the same label as the query
    mask = query_labels[:, None] == candidate_labels[None, :]
    similarities.masked_fill_(mask, float("-inf"))

    # find the k hardest negatives for each query
    scores, indices = torch.topk(similarities, k, dim=1)

    return scores, indices


def main():
    # same flags and defaults as the CUDA versions (see args.h)
    parser = argparse.ArgumentParser()
    parser.add_argument("-B", type=int, default=32, help="number of queries")
    parser.add_argument("-N", type=int, default=100_000, help="number of candidates")
    parser.add_argument("-D", type=int, default=128, help="embedding dimension")
    parser.add_argument("-k", type=int, default=10, help="negatives per query")
    parser.add_argument("-i", type=int, default=100, help="timed iterations")
    args = parser.parse_args()

    device = "cuda"

    B, N, D, k = args.B, args.N, args.D, args.k

    torch.manual_seed(42)

    # generate random normalized embeddings
    queries = F.normalize(torch.randn(B, D, device=device), dim=1)
    candidates = F.normalize(torch.randn(N, D, device=device), dim=1)

    # generate class labels
    query_labels = torch.randint(0, 100, (B,), device=device)
    candidate_labels = torch.randint(0, 100, (N,), device=device)

    # warm up the GPU so that benchmark doesn't include init time 
    for _ in range(20):
        hard_negative_mining(
            queries, candidates, query_labels, candidate_labels, k
        )

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    iterations = args.i

    start.record()

    for _ in range(iterations):
        scores, indices = hard_negative_mining(
            queries, candidates, query_labels, candidate_labels, k
        )

    end.record()
    torch.cuda.synchronize()

    latency_ms = start.elapsed_time(end) / iterations

    print("GPU:", torch.cuda.get_device_name(0))
    print("Scores shape:", scores.shape)
    print("Indices shape:", indices.shape)
    print(f"Average latency: {latency_ms:.4f} ms")
    print("First query indices:", indices[0].tolist())
    print("First query scores:", scores[0].tolist())


if __name__ == "__main__":
    main()
