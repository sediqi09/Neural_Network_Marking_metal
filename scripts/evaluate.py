import argparse
from difflib import SequenceMatcher

import pandas as pd


def cer(reference: str, hypothesis: str) -> float:
    reference = str(reference)
    hypothesis = str(hypothesis)
    dp = [[0] * (len(hypothesis) + 1) for _ in range(len(reference) + 1)]
    for i in range(len(reference) + 1):
        dp[i][0] = i
    for j in range(len(hypothesis) + 1):
        dp[0][j] = j
    for i in range(1, len(reference) + 1):
        for j in range(1, len(hypothesis) + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
                           dp[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]))
    return dp[-1][-1] / max(1, len(reference))


def wer(reference: str, hypothesis: str) -> float:
    r = str(reference).split()
    h = str(hypothesis).split()
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
                           dp[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    return dp[-1][-1] / max(1, len(r))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="CSV with reference_transcription and predicted_transcription")
    args = parser.parse_args()
    data = pd.read_csv(args.csv)
    required = {"reference_transcription", "predicted_transcription"}
    missing = required.difference(data.columns)
    if missing:
        raise SystemExit(f"Missing columns: {sorted(missing)}")

    cers = [cer(r, p) for r, p in zip(data["reference_transcription"], data["predicted_transcription"])]
    wers = [wer(r, p) for r, p in zip(data["reference_transcription"], data["predicted_transcription"])]
    exact = sum(str(r).strip() == str(p).strip() for r, p in zip(data["reference_transcription"], data["predicted_transcription"])) / len(data)
    print(f"CER: {sum(cers)/len(cers):.4f}")
    print(f"WER: {sum(wers)/len(wers):.4f}")
    print(f"Line Exact Match: {exact:.4f}")


if __name__ == "__main__":
    main()
