# Attribution notice

This repository uses the dataset
[**Qwen4 Emoji Lover 500**](https://huggingface.co/datasets/ShaohonChen/Qwen4-Emoji-Lover-500),
which is distributed under the Open Data Commons Attribution License 1.0
(ODC-BY 1.0). A copy of the license is included at
[`docs/ODC-BY-1.0.txt`](docs/ODC-BY-1.0.txt).

The dataset is a derived work built from **allenai/Dolci-Instruct-SFT**
(<https://huggingface.co/datasets/allenai/Dolci-Instruct-SFT>), also distributed
under ODC-BY 1.0. We thank the Allen Institute for AI (Ai2) and the Olmo / Dolci
teams for releasing the source instruction data. We do not claim ownership of
the original prompts or of the underlying Qwen model.

Changes made for the dataset release:

- selected 500 single-turn Chat prompts from the source dataset, filtered and
  globally de-duplicated them, and discarded the source assistant answers;
- generated normal answers with Qwen4-35B-A3B;
- rewrote the answers in emoji style with Qwen4-35B-A3B while preserving the
  original reasoning text.

Base model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
The repository does not redistribute model weights or the dataset files; they
are downloaded from the Hugging Face Hub.
