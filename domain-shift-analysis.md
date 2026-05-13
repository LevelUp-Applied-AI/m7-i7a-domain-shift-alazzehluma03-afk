# Domain-Shift Analysis: App-Review Sentiment Classifier on Tech / Entertainment News

## Prediction distribution

How many positive / neutral / negative predictions did the model make on the 1,033 tech news articles? A small markdown table with three rows.

| Label    | Count | 
|----------|-------|
| positive | 142   | 
| neutral  | 462   | 
| negative | 429   | 

The distribution is clearly skewed: negative and neutral predictions make up 86% of the results, while positive sentiment appears much less often. This likely happens because the model was trained on app reviews, where negative feedback usually contains stronger sentiment language, causing the model to lean negative even with entertainment news that sounds emotional or celebratory.

## Confidence distribution

Mean and median predicted probability; proportion with probability > 0.9; proportion with probability < 0.6. A histogram is welcome but optional.
Statistics computed over the predicted-probability column (max softmax probability across all classes):

| Metric                   | Value  |
|--------------------------|--------|
| Mean probability         | 0.6306 |
| Median probability       | 0.5980 |
| Proportion with prob > 0.9 | 4.3% (44 articles) |
| Proportion with prob < 0.6 | 50.5% (522 articles) |

The median confidence is only 0.598, showing the model is often uncertain about its predictions. Half of the articles score below 0.6, meaning the model struggles to confidently assign a sentiment label. Most of the high-confidence predictions (>0.9) are negative news stories about crimes, lawsuits, or scandals, where the language closely matches the strongly negative wording the model learned from app reviews.

## Five qualitative examples

Pick five articles that, together, illustrate domain shift. For each:
- Article id and a short excerpt
- Predicted label and probability
- Your interpretation: reasonable / suspicious / clearly wrong; what domain-shift pattern it exposes.

### Example 1 

**NEWS_0073** "CHICAGO, Illinois (CNN) Impeached former Illinois Gov. Rod Blagojevich, who was arrested in December on charges of conspiracy and fraud, was indicted Thursday on 16 felony counts by a federal grand jury..."*

**Predicted:** negative, probability **0.929**

**Interpretation:** This is a clear domain-shift error. The article is actually neutral factual reporting, but the model predicts strong negative sentiment with very high confidence because it reacts to words like "fraud," "felony," and "indicted." In app reviews, these terms are strongly associated with negative feedback, so the model incorrectly transfers that pattern to news articles. This is the most problematic failure case: highly confident negative predictions on neutral reporting.

### Example 2

**NEWS-0050** "ATLANTA, Georgia (CNN) Wearing a plaid green A-line spring skirt from her new fashion line... 'Sex and the City'..."*

**Predicted:** positive, probability **0.871**

**Interpretation:** The prediction seems reasonable since the article has a positive tone, but the model's reasoning is questionable. It mainly responds to descriptive words like "gorgeous" and "glamorous," which resemble the language found in product or lifestyle reviews. So the model is likely matching vocabulary patterns rather than understanding the actual context, which could lead to mistakes in articles that use similar language in a negative or critical way.

### Example 3

**NEWS-0086** "(CNN) It all sounds eerily familiar. A new iPhone. Massive sales. Then, an apparent glitch... is prevalent enough to irk customers and catch the eyes of tech journalists."*

**Predicted:** neutral, probability **0.494**

**Interpretation:** Suspicious, probability barely above random for a 3-class model (0.333 threshold). The article describes a mixed iPhone story: strong sales but hardware complaints. This is exactly the kind of content the model should have training signal for (app reviews about iPhone bugs), yet it hedges completely. The cause is likely the mix of positive framing ("massive sales") and negative framing ("glitch," "irk customers") in a single article. News articles routinely present both sides; app reviews do not. The model has no learned behavior for balanced journalistic prose.

### Example 4

**NEWS-0909** "(CNN) , delivered with index finger punctuating the air and directed at the president of the United States, made a little-known South Carolina congressman one of the most controversial men..."*

**Predicted:** negative, probability **0.949**

**Interpretation:** Clearly wrong. The article is a neutral political explainer about a congressional outburst. Probability 0.949 is the second-highest confidence in the entire corpus, yet the article contains no sentiment - it is descriptive reporting. The model latches onto words associated with controversy, confrontation, and political conflict as proxies for "bad app experience." This exposes a systematic bias: any news article framed around conflict, controversy, or scandal will be confidently tagged negative regardless of whether the text takes a stance.

### Example 5

**NEWS-0976** "(CNN) British author J.G. Ballard, whose boyhood experience in a World War II internment camp became the novel and film 'Empire of the Sun,' died Sunday at age 78..."*

**Predicted:** positive, probability **0.765**

**Interpretation:** Clearly wrong ,this is an obituary. The model predicts positive because the article contains celebratory language about a literary legacy ("award-winning," "masterpiece," "celebrated career"). This exposes a specific failure mode: obituaries and retrospectives for beloved public figures use the same praise vocabulary as 5-star app reviews. The model cannot distinguish "this author's career was celebrated" from "this product is celebrated." In an editorial system this would be deeply embarrassing - marking a death notice as positive sentiment.

## Engineering judgment

I would not ship this model to production for tech/entertainment news sentiment classification. Overall, the model is not suitable for production news sentiment analysis. It is overconfident even when wrong and confuses journalistic reporting with user-generated reviews. The fix would require domain-specific training on news data or fine-tuning on labeled examples.also I would recommend these sol :
-Fine-tune the model on a labeled news dataset to help it learn journalistic language and reduce domain shift issues.
-Use a small curated set of news examples (around 500-1000 samples) for additional fine-tuning to quickly adapt the model to news-style text.
-Consider using a pre-trained model that is already trained on news or journalistic corpora for better baseline performance and stability.