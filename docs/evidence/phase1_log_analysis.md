# Log analysis: runs/phase1 (26 runs)

| dataset | status | model calls | tool calls | tool errors | lost | retried | dup | \n quotes | claims | tokens | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stanfordnlp/imdb | completed | 3 | 16 | 0 | 0 | 0 | 0 | 0 | 13 | 11,244 | 32.36 |
| uoft-cs/cifar10 | completed | 4 | 12 | 1 | 1 | 0 | 0 | 0 | 8 | 13,272 | 38.79 |
| rajpurkar/squad | completed | 4 | 12 | 1 | 0 | 1 | 0 | 0 | 8 | 15,283 | 47.58 |
| ylecun/mnist | completed | 5 | 20 | 1 | 1 | 0 | 0 | 1 | 16 | 19,730 | 59.18 |
| fancyzhx/ag_news | completed | 4 | 14 | 3 | 3 | 1 | 0 | 1 | 8 | 15,871 | 48.19 |
| cornell-movie-review-data/rotten_tomatoes | completed | 4 | 15 | 0 | 0 | 0 | 0 | 0 | 12 | 15,889 | 47.86 |
| dair-ai/emotion | completed | 5 | 19 | 2 | 2 | 1 | 0 | 2 | 14 | 23,459 | 58.66 |
| openai/gsm8k | turn_limit | 12 | 29 | 20 | 16 | 13 | 0 | 5 | 6 | 60,673 | 143.44 |
| nyu-mll/glue | completed | 8 | 55 | 8 | 7 | 7 | 0 | 0 | 44 | 104,117 | 103.35 |
| aps/super_glue | completed | 6 | 45 | 22 | 20 | 10 | 0 | 0 | 20 | 52,632 | 79.65 |
| Helsinki-NLP/opus-100 | completed | 5 | 8 | 1 | 1 | 0 | 0 | 1 | 4 | 21,880 | 55.94 |
| PolyAI/minds14 | completed | 7 | 27 | 15 | 14 | 8 | 1 | 2 | 9 | 42,805 | 88.61 |
| winvoker/turkish-sentiment-analysis-dataset | completed | 6 | 8 | 3 | 1 | 2 | 0 | 1 | 2 | 13,466 | 68.93 |
| pythainlp/wisesight_sentiment | crashed (crash: ReadError: [Errno 65] No route to host) | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 1,401 | 122.53 |
| ai-forever/kinopoisk-sentiment-classification | completed | 4 | 5 | 1 | 1 | 0 | 0 | 1 | 1 | 6,744 | 31.74 |
| shmuhammad/AfriSenti-twitter-sentiment | completed | 3 | 9 | 0 | 0 | 0 | 0 | 0 | 6 | 12,242 | 20.63 |
| Sp1786/multiclass-sentiment-analysis-dataset | completed | 5 | 6 | 2 | 1 | 1 | 0 | 1 | 1 | 10,058 | 30.77 |
| Recognai/sentiment-banking | completed | 2 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 3,054 | 10.51 |
| TimKoornstra/financial-tweets-sentiment | completed | 4 | 10 | 2 | 0 | 1 | 0 | 0 | 5 | 11,436 | 50.64 |
| Jean-Baptiste/financial_news_sentiment | completed | 4 | 8 | 2 | 0 | 2 | 0 | 0 | 3 | 8,195 | 37.42 |
| pythainlp/wisesight_sentiment | completed | 10 | 31 | 7 | 2 | 6 | 0 | 0 | 21 | 81,388 | 63.7 |
| FinGPT/fingpt-sentiment-train | completed | 2 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 3,014 | 17.19 |
| AI-Lab-Makerere/beans | completed | 4 | 12 | 3 | 3 | 1 | 0 | 3 | 6 | 12,698 | 33.67 |
| mozilla-foundation/common_voice_17_0 | completed | 2 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 3,030 | 12.81 |
| bigcode/the-stack | completed | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 4,229 | 23.65 |
| allenai/c4 | completed | 3 | 17 | 1 | 1 | 0 | 0 | 1 | 13 | 17,148 | 19.21 |

Totals: {'model_calls': 120, 'tool_calls': 393, 'tool_errors': 95, 'lost_after_error': 74, 'retried_after_error': 54, 'duplicate_claims': 1, 'literal_newline_quotes': 19, 'claims': 220, 'tokens': 584958, 'runs': 26, 'runs_with_errors': 18, 'runs_with_lost_claims': 15}
Tool-call error rate: 95/393 = 24.2%
Failed claim calls never recovered: 74 (in 15 of 26 runs)

## Tool errors by kind

-  33  quote not found in card  e.g. uoft-cs/cifar10: 'with 10 classes...\n         0 airplane\n         1 automobile\n         '; ylecun/mnist: 'size_category:\\n- 10K<n<100K'; fancyzhx/ag_news: 'size_categories:\\n- 100K<n<1M'
-  29  other: claim_type must be one of row_count, split_names, columns, l  e.g. nyu-mll/glue: 'Size of the generated dataset: 1.5 MB'; nyu-mll/glue: 'Size of the generated dataset: 28 MB'; nyu-mll/glue: 'Size of the generated dataset: 107 MB'
-  16  names missing  e.g. openai/gsm8k: '- question: The question string to a grade school math problem.'; openai/gsm8k: '- answer: The full solution string to the `question`. It contains mult'; PolyAI/minds14: 'Every config only has the `"train"` split'
-   7  category missing  e.g. rajpurkar/squad: 'size_categories:\n- 10K<n<100K'; nyu-mll/glue: 'size_categories:\n- 10K<n<100K'; aps/super_glue: 'size_categories:\n- 10K<n<100K'
-   3  other: quote is required  e.g. openai/gsm8k: ''; pythainlp/wisesight_sentiment: ''; pythainlp/wisesight_sentiment: ''
-   2  unknown split  e.g. openai/gsm8k: '|main    | 7473|      1319|'; openai/gsm8k: '|socratic| 7473|      1319|'
-   2  other: unknown tool 'check_card'; tools are record_plan, get_card,   e.g. aps/super_glue: ''; TimKoornstra/financial-tweets-sentiment: ''
-   2  number_text missing  e.g. pythainlp/wisesight_sentiment: '| # q       | 476   | 42    | 57    |'; pythainlp/wisesight_sentiment: '| # q       | 476   | 42    | 57    |'
-   1  size category 'unknown'  e.g. winvoker/turkish-sentiment-analysis-dataset: '- unknown'

## Prompt tokens by turn (mean over runs that reached the turn)

- turn  1:    1,322 tokens  (26 runs)
- turn  2:    3,297 tokens  (25 runs)
- turn  3:    4,945 tokens  (22 runs)
- turn  4:    5,365 tokens  (18 runs)
- turn  5:    6,827 tokens  (10 runs)
- turn  6:    8,742 tokens  (6 runs)
- turn  7:   10,110 tokens  (4 runs)
- turn  8:   11,140 tokens  (3 runs)
- turn  9:    7,624 tokens  (2 runs)
- turn 10:    7,792 tokens  (2 runs)
- turn 11:    5,881 tokens  (1 runs)
- turn 12:    6,005 tokens  (1 runs)
