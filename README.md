# Bangla Intent SLMs

Repository: `bangla-intent-slms`

## Paper title

*From Prompting to Parameter-Efficient Fine-Tuning: Evaluating Small Open-Weight Language Models for Bengali Intent Detection*

## Goal

This research conducts an extensive empirical investigation of small open-weight language models for Bengali intent classification across a large, fine-grained, and highly imbalanced inventory of intents. It studies pretrained SLMs through prompting and parameter-efficient fine-tuning, while also comparing them with classical machine-learning methods, conventional deep-learning classifiers, pretrained encoder baselines, and compact task-specific models as part of the broader evaluation. The compact-model study includes BanglaIntentLite, a CNN-BiGRU classifier, and BanglaIntentFormer, a small transformer trained from scratch to separate the effects of transformer architecture from large-scale language pretraining. An optional hierarchical BanglaIntentFormer jointly learns the dataset's 18 domains and 60 intents to investigate whether domain supervision improves rare and confusable intents; it will only be presented as a proposed novel method if a complete related-work review supports that claim. The study examines overall and per-intent performance, rare-intent behavior, output reliability, computational efficiency, and the relationship between declared Bengali support and practical task performance. Its central goal is to determine how much Bengali task-specific fine-tuning improves over prompting alone, where SLMs stand relative to established classification approaches, and whether their performance gains justify the associated computational cost.
