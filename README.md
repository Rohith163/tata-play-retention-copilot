# Overview

The retention desk has one month of April 2026 cancellations to predict from subscriber activity through March 31. This project connects the cleaned SQLite records to churn scores, spend estimates, support tickets and policy-backed retention briefs. The data, prices and policies are fictional. All currency figures are INR.

# Reproduce

Use Python 3.12. The commands below run from the repository root in a POSIX shell. On Windows PowerShell activate the environment with `.venv\Scripts\Activate.ps1` in step 2. The first retrieval run downloads the Chroma ONNX version of all-MiniLM-L6-v2. The mock client runs offline. For optional live access, export LLM_MODE=live and LLM_API_KEY, optionally LLM_URL, in the process environment. Keep local secrets in an ignored .env and load them before running. Leave live mode unset to reproduce these results.

1. `python -m venv .venv`
2. `source .venv/bin/activate`
3. `python -m pip install -r requirements.txt`
4. `python generate_data.py`
5. `python foundation.py`
6. `python churn.py`
7. `python spend.py`
8. `python llm_client.py`
9. `python tickets.py`
10. `python policy.py`
11. `python copilot.py`

# Part A

The generator reported 2,415 subscriber rows, 13,055 recharge rows, 150 tickets and five policy files. The audit below uses the original CSV types and denominators. Cleaning removed exact duplicates before normalizing city aliases, case, whitespace and renewal flags. Ages outside 10–100 became missing. Orphan recharges were removed, statuses lowercased and dates parsed. Malformed amount strings were rebuilt from the subscriber's monthly recharge. Pre-existing missing values remained missing so training-only imputers could learn their replacements without seeing validation or test rows. Plans retain their original data.

The Premium groupby independently confirmed INR 1,471,199. The left join retains subscribers even when the successful recharge key is null. An inner join requires a matching success and would omit all 76, including the 68 new subscribers. For exactly one top spender per city, ROW_NUMBER with subscriber ID as tie-breaker selects one reproducibly. RANK and DENSE_RANK both award first place to every tied spender. TP00010 made five successful recharges of INR 498.


```text
(2415, 17) duplicate rows 15
                            type  missing  percent
subscriber_id             object        0     0.00
city                      object        0     0.00
plan_id                   object        0     0.00
tenure_months              int64        0     0.00
age                      float64       99     4.10
payment_mode              object      116     4.80
auto_renew                object        0     0.00
add_on_count               int64        0     0.00
monthly_recharge_inr       int64        0     0.00
hours_watched_per_week   float64        0     0.00
hd_hours_per_week        float64        0     0.00
sports_hours_per_week    float64        0     0.00
channels_watched           int64        0     0.00
support_calls_90d          int64        0     0.00
closure_request_logged    object        0     0.00
next_cycle_recharge_inr  float64      516    21.37
churned                    int64        0     0.00
(13055, 6) duplicate rows 60
                 type  missing  percent
recharge_id    object        0      0.0
subscriber_id  object        0      0.0
recharge_date  object        0      0.0
amount_inr     object        0      0.0
status         object        0      0.0
channel        object        0      0.0
IDs, invalid ages, city and renew variants 2400 6 22 6
Recharge IDs, malformed amounts, status variants, orphans 12995 366 6 10
City and renew edits 892 695
Invalid ages after deduplication 6
city
Mumbai       524
Delhi        436
Chennai      391
Bengaluru    386
Hyderabad    262
Pune         245
Kolkata      156
Name: count, dtype: int64 auto_renew
No     1355
Yes    1045
Name: count, dtype: int64 age             104
payment_mode    114
dtype: int64 514
Status edits 5099
Amounts rebuilt 364
Dates parsed 12985 status
success    11442
failed      1422
pending      121
Name: count, dtype: int64 6457573
   plan_name  revenue  average  subscribers
     Premium  1471199   860.35          339
    Standard  1323622   492.60          559
 Standard HD  1283471   645.61          407
Premium Plus  1262398  1075.30          228
       Basic   782554   326.61          493
  Basic Lite   334329   224.83          298
76
68
city
Bengaluru    10
Chennai      10
Mumbai        6
Delhi         5
Hyderabad     5
Pune          4
Kolkata       2
Name: count, dtype: int64
         city subscriber_id  total  rank  dense  position
1425  Kolkata       TP00074   6876     1      1         1
1426  Kolkata       TP00917   6876     1      1         2
1427  Kolkata       TP00143   6582     3      2         3
1428  Kolkata       TP01355   6582     3      2         4
  recharge_id recharge_date  amount_inr  running_total
0     R000053    2025-10-15         498            498
1     R000055    2025-12-15         498            996
2     R000056    2026-01-15         498           1494
3     R000057    2026-02-15         498           1992
4     R000058    2026-03-13         498           2490
```

# Part B

| Framing question | Answer |
|---|---|
| Decision | Flag an account for a retention offer before April. |
| Actor | The retention desk reviews flagged accounts and chooses a policy-eligible offer. |
| Target | churned, indicating cancellation during April 2026. |
| Type | Binary category with 514 positives among 2,400 subscribers (21.42%). |
| Error cost | A missed churner costs 1,200. A needless offer costs 300. |

Training rows fit every transformer, estimator and CV fold. Validation rows compare models and determine their cheapest alert thresholds. The held-out test set measures performance after those choices. No imputer, scaler, encoder or threshold search saw test rows. The training-only tenure mean differs from the population mean because the random split contains a different mix of tenures.

A closure request is recorded during departure, and next-cycle recharge becomes known after the outcome. The leakage experiment exploits both pieces of future information and therefore cannot drive March decisions. The deeper tree fits increasingly specific combinations of training observations. Its training accuracy continues rising beyond depth six while validation F1 falls, because greedy splits can capture chance patterns.

The logistic grid covers five settings and 25 fold fits. The forest grid covers 45 settings and 225 fold fits, plus a final refit for each search. Logistic regression has lower fold-to-fold F1 variation, which makes its estimated performance less sensitive to the particular training sample. Select the forest at 0.30 because it gives the lowest validation cost. Logistic coefficients are easier to explain, but the forest captures interactions and the desk can inspect the facts behind each alert. The selection stayed fixed for testing even though logistic regression subsequently incurred a lower test cost. No action costs 123,600 on test and offering everyone costs 113,100. The selected forest costs 54,900, or 44.4% of no action.

In the logistic model, more support calls and more failed payments each raise the estimated odds of cancellation, holding other inputs fixed. Longer tenure lowers those odds. The fitted forest was reloaded and reproduced every test probability exactly. Validation and test metric vectors below are ordered as accuracy, precision, recall and F1.


```text
Missing recency 76 rows and positives [(1440, 308), (480, 103), (480, 103)]
Baseline [0.7854 0.     0.     0.    ]
Leakage experiment train accuracy 1.0 validation [0.9833 0.9612 0.9612 0.9612]
Forest train accuracy 1.0 validation [0.8229 0.625  0.4369 0.5143]
Logistic train accuracy 0.8333333333333334 validation [0.8333 0.6456 0.4951 0.5604]
Tree train accuracy 1.0 validation [0.75   0.4286 0.4951 0.4595]
Width, median age, train/full tenure 31 38.0 22.65277777777778 22.46
depth / train accuracy / validation F1 1 0.8146 0.4339
depth / train accuracy / validation F1 2 0.8319 0.4129
depth / train accuracy / validation F1 3 0.8389 0.4076
depth / train accuracy / validation F1 4 0.8438 0.4217
depth / train accuracy / validation F1 5 0.8625 0.5288
depth / train accuracy / validation F1 6 0.8826 0.5446
depth / train accuracy / validation F1 7 0.9076 0.488
depth / train accuracy / validation F1 8 0.9243 0.4893
depth / train accuracy / validation F1 9 0.9437 0.4679
depth / train accuracy / validation F1 10 0.9569 0.4404
Logistic CV {'model__C': 100} 0.5073073164050608 0.03516537029933597
Logit coefficients [('num__tenure_months', -0.5112), ('num__support_calls_90d', 1.0747), ('num__n_failed_6m', 0.2111)]
Logistic validation threshold/cost [(0.1, 65400), (0.15, 61200), (0.2, 56400), (0.25, 60600), (0.3, 61500), (0.35, 62400), (0.4, 63900), (0.45, 66600), (0.5, 72300), (0.55, 75300), (0.6, 79500), (0.65, 80400), (0.7, 85800), (0.75, 88500), (0.8, 91800), (0.85, 98400), (0.9, 109200)]
Forest CV {'model__max_depth': 8, 'model__max_features': 5, 'model__n_estimators': 100} 0.43854471624586566 0.06136482318502486
Top five [('num__support_calls_90d', 0.1961), ('num__recency_days', 0.0906), ('num__tenure_months', 0.0818), ('num__n_success_6m', 0.0786), ('num__hd_hours_per_week', 0.0668)]
Forest validation threshold/cost [(0.1, 76800), (0.15, 63600), (0.2, 55800), (0.25, 54300), (0.3, 53100), (0.35, 58800), (0.4, 58200), (0.45, 66000), (0.5, 75600), (0.55, 89700), (0.6, 100500), (0.65, 107100), (0.7, 109200), (0.75, 118800), (0.8, 122400), (0.85, 122400), (0.9, 123600)]
Selected by validation (53100, 'Forest', 0.3)
Logistic test TN FP FN TP 275 102 17 86 metrics [0.7521 0.4574 0.835  0.5911] cost 51000
Forest test TN FP FN TP 310 67 29 74 metrics [0.8    0.5248 0.7184 0.6066] cost 54900
```

# Part C

More centroids can only improve the best achievable within-cluster squared distance. Two clusters have the clearest separation, but four capture distinct viewing, tenure and spending patterns with smaller incremental inertia gains beyond the elbow. Segment IDs are unordered. Churn was used only to profile the fitted segments.

| Segment | Retention desk action |
|---|---|
| Light viewers | Review whether a lower-priced plan fits their usage. |
| Regular viewers | Offer a channel-pack review based on their viewing habits. |
| Premium | Prioritize service-quality follow-up. |
| At-Risk | Offer early onboarding support and check for recharge problems. |

Lasso can assign the shared signal to one correlated predictor and set a redundant coefficient to zero. Its absolute-value penalty makes exact zeros possible. The five-subsample experiment shows why individual ordinary least-squares viewing coefficients merit caution even when predictions are accurate. Ridge stabilizes those coefficients by shrinking them together. The risk ranking multiplies churn probability by conditional spend if retained. The 15-account list comes from test subscribers whose outcomes are already known and illustrates the prioritization method.


```text
K, inertia, silhouette 2 3728.22 0.4199
K, inertia, silhouette 3 2812.96 0.3464
K, inertia, silhouette 4 2193.93 0.34
K, inertia, silhouette 5 1781.09 0.3434
K, inertia, silhouette 6 1502.48 0.344
K, inertia, silhouette 7 1292.83 0.3638
K, inertia, silhouette 8 1191.42 0.3355
   tenure_months  hours_watched_per_week  monthly_recharge_inr   churned  count             name
0      23.583474                7.077066            301.325464  0.224283    593    Light viewers
1      34.162063               22.238858            559.727440  0.134438    543  Regular viewers
2      34.202083               33.638958            942.322917  0.106250    480          Premium
3       6.316327               14.850765            513.507653  0.327806    784          At-Risk
Scaled example, distances, assignment [[-1.20627171 -0.32258073 -0.14289152]] [1.70826648 2.09366501 3.11703535 0.15294719] At-Risk
                        hours_watched_per_week  hd_hours_per_week  sports_hours_per_week  channels_watched
hours_watched_per_week                1.000000           0.978803               0.946901          0.937840
hd_hours_per_week                     0.978803           1.000000               0.926689          0.920845
sports_hours_per_week                 0.946901           0.926689               1.000000          0.891373
channels_watched                      0.937840           0.920845               0.891373          1.000000
hours_watched_per_week above 0.9: {}
hd_hours_per_week above 0.9: {'hours_watched_per_week': 0.9788028063238217}
sports_hours_per_week above 0.9: {'hours_watched_per_week': 0.9469007133701174, 'hd_hours_per_week': 0.9266893059580039}
channels_watched above 0.9: {'hours_watched_per_week': 0.9378396051698829, 'hd_hours_per_week': 0.9208447778701108}
Train/test 1508 378
linearregression {} CV/test R2, MAE, RMSE 0.9941145199647703 0.9929951843387628 20.15673505980179 24.701480538036595
ridge {'ridge__alpha': 0.01} CV/test R2, MAE, RMSE 0.9941145214761355 0.9929954387100552 20.156357101031677 24.70103203197457
lasso {'lasso__alpha': 0.1} CV/test R2, MAE, RMSE 0.9941211630059918 0.9930250563326836 20.113493930121134 24.64875460862647
Zero coefficients ['tenure_months' 'hours_watched_per_week' 'channels_watched']
LinearRegression population SD 1.9451437152262696
Ridge population SD 0.8955216720008168
Priority total INR and observed churners 8716.53 12
```

# Part D

With 13 examples, the classifier correctly routed 142 of 146 readable tickets. The four remaining mistakes each involve two intents, including a negated cancellation and a billing reference describing an earlier event. Label the current requested action as primary and annotate negation explicitly. Route genuinely ambiguous cases for human triage and test on held-out mixed-intent examples. Extra reasoning tokens might help on a multi-step eligibility decision with competing rules. A four-way routing task can return a bare label directly.

The extractor encountered 32 first-attempt failures. The parser recovered 28 and sent four unreadable tickets for manual review. In production, the desk would retain the original ticket and request clarification before taking action.


```text
401 {'error': {'message': 'Missing or invalid Authorization header'}}
404 {'error': {'message': 'Not Found'}}
200 {'model': 'openai/gpt-4o-mini', 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'I do'}, 'finish_reason': 'length'}], 'usage': {'prompt_tokens': 6, 'completion_tokens': 3}}
I do not know your name.
Your name is Asha.
Total requests and recovered rate limits 33 3
weak valid, correct, accuracy, retries 0 0 0.0 18
zero_shot valid, correct, accuracy, retries 146 123 0.8424657534246576 18
few_shot valid, correct, accuracy, retries 146 142 0.9726027397260274 18
ticket_id                                                                                                  text true_category     few_shot
    T0041    Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan.   plan_change      billing
    T0094                                  I want to cancel my subscription because the picture keeps freezing.  cancellation       signal
    T0110              Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night.        signal cancellation
    T0136 Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help.        signal cancellation
Parsed urgency 3
[(('urgency',), 'less_than_equal')]
[(('category',), 'literal_error')]
Counter({('valid', 1): 118, 'null ID': 75, 'refund': 31, ('valid', 2): 28, ('manual_review', 3): 4}) Counter({'chatty invalid JSON': 12, 'invalid category': 10, 'urgency outside range': 6, 'unreadable': 4}) rate limit retries 23
```

### Policy retrieval

The index uses cosine distance and Chroma's ONNX all-MiniLM-L6-v2. The keyword baseline misses paraphrases such as top-up and recharge. Semantic retrieval can match the underlying meaning even with different wording. The roaming question has the highest unanswerable similarity because its service and mobile-app wording resembles a support question. At the chosen threshold of 0.32 the observed separation window is only 0.0303. The smaller windows sometimes split a rule from its condition. Even when the answer phrase survives, the mock may select a different fragment.


```text
Window 400 chunks 13 facts in chunks / answers 12 12
Chunks per file {'cancellation_policy.txt': 2, 'plan_change_policy.txt': 3, 'recharge_and_refund_policy.txt': 3, 'retention_offers_policy.txt': 3, 'technical_support_policy.txt': 2}
Top 3 / top 1 / keyword hits 12 12 9
Answerable min/mean/max {'min': 0.33399319648742676, 'mean': 0.5135308901468912, 'max': 0.6365549564361572}
                                             question  top1_similarity
                 Who won the cricket world cup final?         0.069392
           Give me a recipe for paneer butter masala.        -0.046615
           Does the company offer a student discount?         0.295445
Is international roaming available on the mobile app?         0.303702
Gap 0.030290722846984863 fallbacks 4 ungrounded unique answers ['As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.']
Window 200 chunks 25 facts in chunks / answers 11 8
```

### Retention offers

Apply the first matching row. Each valid brief passed the ID, risk-band, policy-source and offer checks after the SQL feature row reproduced its saved probability to four decimal places.

| Risk and facts | Action |
|---|---|
| High, at least three failed recharges | Auto-renew setup call and seven-day grace extension |
| Other High, tenure at least 12 months | 15% loyalty discount on the next three recharges |
| Remaining High | Free add-on pack for two months |
| Medium or Low | Monitor without an offer |


```text
valid    15
Name: count, dtype: int64
risk_band
High      14
Medium     1
Name: count, dtype: int64 recommended_action
Offer a free add-on pack for 2 months.                                 6
Offer an auto-renew setup call and a 7 day grace extension.            4
Offer a loyalty discount of 15 percent on the next three recharges.    4
No retention offer applies; keep monitoring the account.               1
Name: count, dtype: int64
```

# Limitations and Next Steps

- Synthetic accounts encode generator assumptions. Validate results on authorized operational data before deployment.
- One observation window cannot measure seasonal drift. Backtest across successive billing cycles.
- The mock creates deterministic ticket errors. Evaluate human-adjudicated tickets and response quality separately before replacing it.
- The priority queue is retrospective. Score a fresh cohort and measure incremental retention against a randomized control.
- Sixteen policy questions leave little room for calibrating rejection. Reserve independent borderline questions for threshold evaluation.
- The briefs cover the simulated eligibility rules. A live desk would also need offer history, approval and the 180-day exclusion before issuing a deal.
