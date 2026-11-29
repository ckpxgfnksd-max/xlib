# EVALS

Run 2026-11-28 on a personal archive (numbers from the run before the cache-key change; the rerun after it moved no metric by more than 0.006): 819 posts linked, 758 selected by the filter, 748 with full text. Embeddings: `qwen3-embedding:8b` through an OpenAI-compatible endpoint on a local GPU host. Query instruction: `Instruct: Given a question, retrieve X posts that answer it or bear on it\nQuery:<q>` (queries only). Rerun with `xlib eval <archive>`; the raw report is `eval_report.json` in the data directory.

The query sets come from the archive, so nobody hand-picks the answers (see `xlib/evaluate.py`):

- **Notes, 748 queries.** Query: the filter's own one-line note on a post, usually Chinese for an English post. Relevant: that post. Index: post text only (`text` variant), so the note is not in the document. This is a cross-lingual paraphrase test, and it is the set large enough to decide on.
- **Themes, 15 queries (12 dev, 3 held-out by a fixed hash).** Query: a recurring theme title from a weekly review. Relevant: selected posts by the @authors the theme names, first seen in that week. Labels are noisy, since every post by a named author that week counts.
- **Irrelevant, 10 queries** (`eval/irrelevant.txt`, cat nails, sourdough, guitar chords). They set the floor below which search prints `X 库 · 无相关`.

## Results

Intervals are 95% bootstrap intervals of the mean.

| Configuration | Notes MRR | Notes recall@10 | Themes dev nDCG@10 | Themes held-out nDCG@10 |
|---|---|---|---|---|
| bm25 / text | 0.454 [0.420, 0.489] | 0.521 | 0.099 | 0.050 [0, 0.149] |
| **embed / text** | **0.875 [0.853, 0.897]** | **0.916** | 0.227 | 0.084 [0, 0.180] |
| hybrid (RRF) / text | 0.549 [0.515, 0.582] | 0.647 | 0.083 | 0.073 [0, 0.220] |
| hybrid / text, age boost 0.1 | 0.520 [0.486, 0.552] | 0.640 | 0.065 | 0.073 [0, 0.220] |
| bm25 / text+note | n/a (leaks) | n/a | 0.370 | 0.047 [0, 0.073] |
| embed / text+note | n/a | n/a | 0.317 | 0.130 [0, 0.249] |
| hybrid / text+note | n/a | n/a | 0.382 | 0.142 [0, 0.315] |
| hybrid / text+note, age boost 0.1 | n/a | n/a | 0.350 | 0.105 [0, 0.205] |

## What the numbers decide

- **Embedding beats BM25 and beats equal-weight hybrid.** On 748 queries, embedding MRR is 0.875 and BM25 is 0.454, with intervals far apart. Hybrid with reciprocal rank fusion lands at 0.549: BM25 cannot match Chinese notes to English posts, and equal fusion pulls the embedding ranking down. Shipped mode: `embed`.
- **The theme set cannot separate configurations.** The 3 held-out queries give intervals that span 0 to 0.3 for every row. The dev gap between hybrid (0.382) and embed (0.317) on text+note is within that noise, so it does not override the notes result.
- **Notes go into the index (`text+note`).** The notes set cannot score this variant, since the note would be in the document. It is chosen because the themes set scores text+note higher than text for every mode (dev 0.317 against 0.227 for embed), and because a search should also find a post by what the reader wrote about it.
- **The age boost is off.** It lowered every score it touched by 0.02 to 0.04. The hit block still shows when each post was saved.
- **Floor.** The floor sits 0.005 above the highest top-1 cosine any irrelevant query reached; after the last re-embed it is 0.472. At that floor, 13 of 15 theme queries still return hits, and all 10 irrelevant queries return `无相关`.

## Blind A/B: does the library make answers better? (2026-11-29)

15 discussion questions written from the user's interests, not from the posts (cross-model review, agent cost, unattended agents, one-person companies, kids and AI, human control), plus 2 off-topic controls. Three arms answered every question with the same model (Claude Opus 5.5) and the same instructions:

- **A**: no library.
- **B**: the hit block exactly as `recall` prints it (author, link, the saved one-line note).
- **C**: the hit block plus up to 600 characters of each post's text.

A judge from another family (`gpt-6-astra`, high effort) saw the three answers labelled 甲乙丙 in a random order, with `[Xn]` tags and links removed. It scored each answer 1 to 10 on specific, insight, reliable and useful, and ranked them. Every question was judged twice, the second time in reverse order. Prompts, answers and judge outputs stay private, since the answers quote saved posts.

| | B vs A | C vs A |
|---|---|---|
| Questions ranked better / worse / tied | 4 / 7 / 4 (sign test p = 0.55) | 7 / 6 / 2 (p = 1.0) |
| Mean score difference (of 10) | -0.02 | +0.00 |
| insight | 5.43 vs 4.80 | 5.67 vs 4.80 |
| reliable | 6.37 vs 7.17 | 6.47 vs 7.17 |

Noise: on the two control questions, where all three arms got the same input (`无相关`), arm means still differ by up to 1.4 points, and the judge picked the same winner in both orders on 10 of 15 questions.

What the numbers decide:

- **No average gain.** Neither arm beats no-library over 15 questions. Adding post text (C) does not beat the block alone (B): 6 better, 8 worse.
- **It trades reliability for insight.** With the library, answers carry more ideas the judge had not seen (+0.6 to +0.9) but read as less reliable (-0.7 to -0.8). The judge discounts named claims it cannot check.
- **Clear wins are narrow practitioner questions.** Cross-model review (+2.6, both orders; the deciding posts were @poteto on spending review tokens on empirical tests and @garrytan on falling cross-review value), why adoption is slow (+2.8; @ruima on enterprise context), where humans sign in an agent fleet (+0.7, both orders; @indigox on onboarding agents like hires, @ctatedev on per-write approval).
- **Clear losses are broad questions whose hits are opinions.** Human control after superintelligence (-1.8 / -2.4): the library answers spent their length listing who said what (@sama, @janleike, @alexandr_wang) and dropped mechanisms the no-library answer had (multi-party sign-off, approval for self-modification). Unattended coding agents (-1.1 / -1.6): the library answers followed the posts and lost write-protected acceptance tests and budget caps.

Change this suggests, not yet made or tested: tell the answering agent to use a hit only when it carries a mechanism, number or practice, and never to replace its own reasoning with a list of who said what.

## Round 2: a stricter instruction, plus 10 held-out questions (2026-11-29)

Round 1 suggested telling the agent to answer from its own judgment first and cite only posts that carry a mechanism, number or practice. Round 2 tested that as a new footer on the hit block (arm N, `先按自己的判断回答；只引用带机制、数字或做法的帖子，标 [Xn]；只有观点的帖子不转述，不罗列谁说过什么。`). Ten new questions, written after round 1 and never used to shape the instruction, are the held-out set. All three arms (A no library, B round-1 block, N new footer) were judged together, twice each, as before.

| | Dev (15, as round 1) | Held-out (10) |
|---|---|---|
| B vs A, better / worse / tied | 5 / 7 / 3, mean -0.17 | **1 / 8 / 1, p = 0.04, mean -0.96** |
| N vs A | 5 / 8 / 2, mean -0.09 | **0 / 9 / 1, p = 0.004, mean -1.00** |
| N vs B | 7 / 5 / 3, mean +0.08 | 3 / 3 / 4, mean -0.04 |
| reliable, A / B / N | 7.07 / 6.43 / 6.77 | 6.75 / 5.50 / 5.70 |
| specific, A / B / N | 6.93 / 6.73 / 6.73 | 7.40 / 6.30 / 6.20 |

What the numbers decide:

- **The new instruction does not help.** N is level with B on both sets. It did cut citations (1.8 per answer against 4.3 in B), but N's answers were also shorter (348 characters against about 420), because that agent answered 27 questions in one batch; that confound works against N and is not separable here.
- **On fresh questions the library makes answers worse.** A and B on the held-out set were produced the same way (one batch of 10 each, similar length), so B vs A there is the cleanest comparison in either round: worse on 8 of 10, about one point out of 10. The losses come from reliable and specific: the answers lean on recent claims from posts (for example a price for AI interpretation replacing human interpreters) that the judge cannot check and scores as doubtful, and they give fewer concrete steps.
- **Limit of the judge.** The judge model does not know events after its training data, so it cannot tell a true recent post from an invented one. Part of the reliability penalty may be that, not a real error. A judge with web access, or the user's own blind ratings, would separate the two.

Taken together: injecting hits into the answer does not improve answers for a blind outside reader, and on held-out questions it hurts.

## Round 3: answer first, then list the posts (2026-11-29)

Arm P gets the hit block with a footer that says: write the answer without the posts and cite none of them, then add a section `X 库里相关的` with one line per post that bears on the answer. P answered in the same batch sizes as A and B (17 and 10), so length is not a confound this time: P bodies average 413 characters against about 420 for A, and contain no citations. The judge saw P exactly as a reader would, list included. A, B and P were judged together, twice each.

| | Dev (15) | Held-out (10) | All 25 |
|---|---|---|---|
| P vs B, better / worse / tied | 8 / 4 / 3, mean +0.40 | 7 / 2 / 1, mean +0.62 | 15 / 6 / 4 (sign test p = 0.08) |
| P vs A | 9 / 5 / 1, mean +0.36 | 2 / 6 / 2, mean -0.51 | 11 / 11 / 3 |
| B vs A | 3 / 9 / 3, mean -0.04 | **1 / 9 / 0, p = 0.02, mean -1.14** | **4 / 18 / 3, p = 0.004** |

What the numbers decide:

- **Answer-first removes the harm.** P beats the old in-body use on both sets, and against no library it comes out even over 25 questions (11 better, 11 worse). Its reliability score is back at the no-library level (7.07 against 6.80 on dev, 6.45 against 6.70 held-out).
- **The old in-body use loses again.** B against A on held-out repeats round 2 (1 better, 9 worse). That is the result this change acts on.
- **What the list adds is not measured by this judge.** By construction the body matches a no-library answer, so the list is what is left. A blind outside reader neither rewards nor punishes it. Its point is that the user sees which saved posts bear on the question, which this test does not score.

Shipped: the block footer is now the answer-first instruction. Untested addition: the footer also says to leave out posts whose note gives no content; in round 3 the answering agent listed link-only notes with "adds little".

## Not measured yet

- A judge that can check recent claims, or the user's own blind ratings.
- Whether the separate list is worth its length to the user: needs the user's own ratings.
- Real use: how many `[Xn]` citations end up in deep-research reports over two weeks.
- The 10 selected posts without full text are indexed by their notes only.
