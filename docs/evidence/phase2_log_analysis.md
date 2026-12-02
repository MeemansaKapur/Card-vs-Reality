# Log analysis: runs/phase2 (25 runs)

| dataset | status | model calls | tool calls | tool errors | lost | retried | dup | \n quotes | claims | tokens | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stanfordnlp/imdb | completed | 4 | 15 | 0 | 0 | 0 | 0 | 0 | 12 | 15,871 | 45.23 |
| uoft-cs/cifar10 | completed | 5 | 30 | 9 | 0 | 9 | 0 | 0 | 18 | 23,783 | 50.63 |
| rajpurkar/squad | completed | 3 | 12 | 0 | 0 | 0 | 0 | 0 | 9 | 10,476 | 33.93 |
| ylecun/mnist | completed | 3 | 12 | 0 | 0 | 0 | 0 | 0 | 9 | 9,203 | 35.42 |
| fancyzhx/ag_news | completed | 3 | 13 | 0 | 0 | 0 | 0 | 1 | 10 | 10,822 | 38.74 |
| cornell-movie-review-data/rotten_tomatoes | completed | 4 | 15 | 0 | 0 | 0 | 0 | 0 | 12 | 16,258 | 49.86 |
| dair-ai/emotion | completed | 3 | 16 | 0 | 0 | 0 | 0 | 1 | 13 | 11,401 | 33.12 |
| openai/gsm8k | completed | 3 | 12 | 0 | 0 | 0 | 0 | 1 | 9 | 9,993 | 53.91 |
| nyu-mll/glue | completed | 6 | 40 | 0 | 0 | 0 | 0 | 0 | 37 | 66,391 | 66.15 |
| aps/super_glue | completed | 5 | 45 | 1 | 0 | 1 | 0 | 0 | 41 | 44,240 | 56.95 |
| Helsinki-NLP/opus-100 | completed | 2 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 6,051 | 19.24 |
| PolyAI/minds14 | completed | 3 | 7 | 0 | 0 | 0 | 0 | 1 | 4 | 12,028 | 39.47 |
| winvoker/turkish-sentiment-analysis-dataset | completed | 5 | 8 | 2 | 0 | 2 | 0 | 0 | 3 | 11,514 | 50.87 |
| pythainlp/wisesight_sentiment | completed | 6 | 32 | 8 | 3 | 7 | 1 | 0 | 21 | 46,633 | 84.42 |
| ai-forever/kinopoisk-sentiment-classification | completed | 3 | 4 | 0 | 0 | 0 | 0 | 0 | 1 | 4,822 | 35.67 |
| shmuhammad/AfriSenti-twitter-sentiment | completed | 4 | 10 | 2 | 0 | 2 | 0 | 0 | 5 | 17,359 | 49.25 |
| Sp1786/multiclass-sentiment-analysis-dataset | completed | 3 | 4 | 0 | 0 | 0 | 0 | 0 | 1 | 5,580 | 35.18 |
| Recognai/sentiment-banking | completed | 2 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 3,035 | 21.25 |
| TimKoornstra/financial-tweets-sentiment | completed | 3 | 17 | 0 | 0 | 0 | 0 | 0 | 14 | 9,613 | 35.94 |
| Jean-Baptiste/financial_news_sentiment | completed | 3 | 6 | 0 | 0 | 0 | 0 | 0 | 3 | 5,557 | 36.46 |
| FinGPT/fingpt-sentiment-train | completed | 2 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 3,002 | 23.32 |
| AI-Lab-Makerere/beans | completed | 6 | 18 | 4 | 4 | 0 | 0 | 0 | 11 | 23,085 | 72.75 |
| mozilla-foundation/common_voice_17_0 | completed | 2 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 3,030 | 22.84 |
| bigcode/the-stack | completed | 2 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 2,849 | 23.92 |
| allenai/c4 | completed | 4 | 14 | 1 | 0 | 0 | 0 | 1 | 10 | 24,722 | 35.77 |

Totals: {'model_calls': 89, 'tool_calls': 345, 'tool_errors': 27, 'lost_after_error': 7, 'retried_after_error': 21, 'duplicate_claims': 1, 'literal_newline_quotes': 5, 'claims': 243, 'tokens': 397318, 'runs': 25, 'runs_with_errors': 7, 'runs_with_lost_claims': 2}
Tool-call error rate: 27/345 = 7.8%
Failed claim calls never recovered: 7 (in 2 of 25 runs)

## Tool errors by kind

-   9  number not in quote  e.g. pythainlp/wisesight_sentiment: '| train | valid | test  |\n|-----------|-------|-------|-------|\n| # sa'; pythainlp/wisesight_sentiment: '| train | valid | test  |\n|-----------|-------|-------|-------|\n| # sa'; pythainlp/wisesight_sentiment: '| train | valid | test  |\n|-----------|-------|-------|-------|\n| # sa'
-   8  number_text missing  e.g. uoft-cs/cifar10: 'The CIFAR-10 dataset consists of 60000 32x32 colour images in 10 class'; uoft-cs/cifar10: 'There are 50000 training images and 10000 test images.'; uoft-cs/cifar10: 'There are 50000 training images and 10000 test images.'
-   4  quote not found in card  e.g. AI-Lab-Makerere/beans: 'size_category:\n- 1K<n<10K'; AI-Lab-Makerere/beans: '|train|1034 |'; AI-Lab-Makerere/beans: '|validation|133       |'
-   2  names missing  e.g. shmuhammad/AfriSenti-twitter-sentiment: 'tweet: a string feature.'; shmuhammad/AfriSenti-twitter-sentiment: 'label: a classification label, with possible values including positive'
-   1  other: label_set needs names, number_text or both  e.g. uoft-cs/cifar10: 'The CIFAR-10 dataset consists of 60000 32x32 colour images in 10 class'
-   1  unknown config  e.g. aps/super_glue: '|cb |  250|        56| 250|'
-   1  category missing  e.g. winvoker/turkish-sentiment-analysis-dataset: 'size_categories:\n- unknown'
-   1  size category 'unknown'  e.g. winvoker/turkish-sentiment-analysis-dataset: 'size_categories:\n- unknown'

## Prompt tokens by turn (mean over runs that reached the turn)

- turn  1:    1,322 tokens  (25 runs)
- turn  2:    3,296 tokens  (25 runs)
- turn  3:    5,116 tokens  (20 runs)
- turn  4:    7,335 tokens  (10 runs)
- turn  5:    8,846 tokens  (6 runs)
- turn  6:   10,596 tokens  (3 runs)
