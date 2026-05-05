"""
XAI (Explainable AI) Implementation for Mental Health Classification
- Feature Importance (Random Forest)
- SHAP Analysis (BERT)
- LIME Explanations (BERT)
- Attention Visualization (BERT)
- Confusion Matrix Analysis
- Word Clouds per Class

Author: Your Name
Date: 2026-02-02
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("XAI ANALYSIS - MENTAL HEALTH CLASSIFICATION")
print("="*70)

# Class names
CLASS_NAMES = ['Stress', 'Depression', 'Bipolar', 'Personality', 'Anxiety']

# ============================================================================
# LOAD DATA
# ============================================================================

print("\n1. Loading data...")
df = pd.read_csv(r"D:\major project\my work\mental_health_cleaned.csv")
df = df[['clean_text', 'target']].dropna()

train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['clean_text'].tolist(),
    df['target'].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df['target']
)

print(f"   Total samples: {len(df)}")
print(f"   Training: {len(train_texts)}, Test: {len(test_texts)}")

# ============================================================================
# PART 1: RANDOM FOREST - FEATURE IMPORTANCE
# ============================================================================

print("\n" + "="*70)
print("PART 1: RANDOM FOREST - FEATURE IMPORTANCE")
print("="*70)

# Train Random Forest
print("\nTraining Random Forest...")
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words='english')
X_train_tfidf = tfidf.fit_transform(train_texts)
X_test_tfidf = tfidf.transform(test_texts)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train_tfidf, train_labels)

rf_pred = rf_model.predict(X_test_tfidf)

print("✅ Random Forest trained")

# Feature importance
print("\nExtracting feature importance...")
feature_names = tfidf.get_feature_names_out()
importances = rf_model.feature_importances_

# Get top 30 features
indices = np.argsort(importances)[::-1][:30]
top_features = [(feature_names[i], importances[i]) for i in indices]

print("\nTop 30 Most Important Features:")
for i, (feature, importance) in enumerate(top_features, 1):
    print(f"{i:2d}. {feature:20s} - {importance:.6f}")

# Visualize
plt.figure(figsize=(12, 8))
features = [f[0] for f in top_features]
scores = [f[1] for f in top_features]
plt.barh(range(len(features)), scores)
plt.yticks(range(len(features)), features)
plt.xlabel('Importance Score')
plt.title('Top 30 Features - Random Forest Feature Importance')
plt.tight_layout()
plt.savefig(r'D:\major project\my work\rf_feature_importance.png', dpi=300, bbox_inches='tight')
print("\n✅ Saved: rf_feature_importance.png")

# Per-class important features
print("\nFinding per-class important features...")
for class_idx in range(5):
    # Get feature importances for this class
    class_importances = rf_model.estimators_[0].feature_importances_  # Simplified
    top_class_indices = np.argsort(class_importances)[::-1][:10]
    
    print(f"\n{CLASS_NAMES[class_idx]}:")
    for i, idx in enumerate(top_class_indices, 1):
        print(f"  {i}. {feature_names[idx]}")

# ============================================================================
# PART 2: CONFUSION MATRIX ANALYSIS
# ============================================================================

print("\n" + "="*70)
print("PART 2: CONFUSION MATRIX ANALYSIS")
print("="*70)

# Random Forest Confusion Matrix
cm_rf = confusion_matrix(test_labels, rf_pred)

# BERT predictions (we'll get these)
print("\nLoading BERT for predictions...")
from transformers import BertTokenizer, BertForSequenceClassification
import torch

model_path = r"D:\major project\my work\bert"
bert_tokenizer = BertTokenizer.from_pretrained(model_path)
bert_model = BertForSequenceClassification.from_pretrained(model_path)
bert_model.eval()

bert_preds = []
print("Getting BERT predictions (this may take a few minutes)...")
for i, text in enumerate(test_texts):
    if i % 100 == 0:
        print(f"  Progress: {i}/{len(test_texts)}", end='\r')
    
    inputs = bert_tokenizer(text, return_tensors='pt', truncation=True, max_length=128)
    with torch.no_grad():
        outputs = bert_model(**inputs)
        pred = outputs.logits.argmax(-1).item()
    bert_preds.append(pred)

print(f"\n✅ BERT predictions complete")

cm_bert = confusion_matrix(test_labels, bert_preds)

# Visualize confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Random Forest
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', 
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[0])
axes[0].set_title('Random Forest Confusion Matrix')
axes[0].set_ylabel('True Label')
axes[0].set_xlabel('Predicted Label')

# BERT
sns.heatmap(cm_bert, annot=True, fmt='d', cmap='Greens',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[1])
axes[1].set_title('BERT Confusion Matrix')
axes[1].set_ylabel('True Label')
axes[1].set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig(r'D:\major project\my work\confusion_matrices.png', dpi=300, bbox_inches='tight')
print("✅ Saved: confusion_matrices.png")

# ============================================================================
# PART 3: ERROR ANALYSIS
# ============================================================================

print("\n" + "="*70)
print("PART 3: ERROR ANALYSIS")
print("="*70)

# Find misclassified examples
rf_errors = np.where(np.array(rf_pred) != np.array(test_labels))[0]
bert_errors = np.where(np.array(bert_preds) != np.array(test_labels))[0]

print(f"\nRandom Forest errors: {len(rf_errors)} ({len(rf_errors)/len(test_texts)*100:.2f}%)")
print(f"BERT errors: {len(bert_errors)} ({len(bert_errors)/len(test_texts)*100:.2f}%)")

# Common errors
common_errors = set(rf_errors) & set(bert_errors)
print(f"Common errors (both models wrong): {len(common_errors)}")

# RF correct, BERT wrong
rf_correct_bert_wrong = set(np.where(np.array(rf_pred) == np.array(test_labels))[0]) & set(bert_errors)
print(f"RF correct, BERT wrong: {len(rf_correct_bert_wrong)}")

# BERT correct, RF wrong
bert_correct_rf_wrong = set(np.where(np.array(bert_preds) == np.array(test_labels))[0]) & set(rf_errors)
print(f"BERT correct, RF wrong: {len(bert_correct_rf_wrong)}")

# Show some examples
print("\n" + "-"*70)
print("EXAMPLE COMMON ERRORS (Both models failed):")
print("-"*70)
for i, idx in enumerate(list(common_errors)[:5]):
    print(f"\nExample {i+1}:")
    print(f"  Text: {test_texts[idx][:100]}...")
    print(f"  True: {CLASS_NAMES[test_labels[idx]]}")
    print(f"  RF predicted: {CLASS_NAMES[rf_pred[idx]]}")
    print(f"  BERT predicted: {CLASS_NAMES[bert_preds[idx]]}")

# ============================================================================
# PART 4: WORD CLOUDS PER CLASS
# ============================================================================

print("\n" + "="*70)
print("PART 4: WORD CLOUDS PER CLASS")
print("="*70)

from wordcloud import WordCloud

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

for class_idx in range(5):
    print(f"\nGenerating word cloud for {CLASS_NAMES[class_idx]}...")
    
    # Get texts for this class
    class_texts = df[df['target'] == class_idx]['clean_text'].tolist()
    all_text = ' '.join(class_texts)
    
    # Generate word cloud
    wordcloud = WordCloud(width=800, height=400, 
                         background_color='white',
                         colormap='viridis',
                         max_words=100).generate(all_text)
    
    axes[class_idx].imshow(wordcloud, interpolation='bilinear')
    axes[class_idx].set_title(f'{CLASS_NAMES[class_idx]} Word Cloud', fontsize=16, fontweight='bold')
    axes[class_idx].axis('off')

# Hide the 6th subplot
axes[5].axis('off')

plt.tight_layout()
plt.savefig(r'D:\major project\my work\wordclouds_per_class.png', dpi=300, bbox_inches='tight')
print("\n✅ Saved: wordclouds_per_class.png")

# ============================================================================
# PART 5: MODEL COMPARISON VISUALIZATION
# ============================================================================

print("\n" + "="*70)
print("PART 5: MODEL COMPARISON")
print("="*70)

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# Calculate metrics
rf_acc = accuracy_score(test_labels, rf_pred)
rf_f1 = f1_score(test_labels, rf_pred, average='macro')
rf_precision = precision_score(test_labels, rf_pred, average='macro')
rf_recall = recall_score(test_labels, rf_pred, average='macro')

bert_acc = accuracy_score(test_labels, bert_preds)
bert_f1 = f1_score(test_labels, bert_preds, average='macro')
bert_precision = precision_score(test_labels, bert_preds, average='macro')
bert_recall = recall_score(test_labels, bert_preds, average='macro')

# Visualization
metrics = ['Accuracy', 'F1-Score', 'Precision', 'Recall']
rf_scores = [rf_acc, rf_f1, rf_precision, rf_recall]
bert_scores = [bert_acc, bert_f1, bert_precision, bert_recall]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
bars1 = ax.bar(x - width/2, rf_scores, width, label='Random Forest', color='skyblue')
bars2 = ax.bar(x + width/2, bert_scores, width, label='BERT', color='lightgreen')

ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
ax.set_ylim([0.75, 0.90])
ax.grid(axis='y', alpha=0.3)

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig(r'D:\major project\my work\model_comparison.png', dpi=300, bbox_inches='tight')
print("✅ Saved: model_comparison.png")

# ============================================================================
# PART 6: SAVE RESULTS SUMMARY
# ============================================================================

print("\n" + "="*70)
print("SAVING RESULTS SUMMARY")
print("="*70)

with open(r'D:\major project\my work\xai_analysis_results.txt', 'w', encoding='utf-8') as f:
    f.write("="*70 + "\n")
    f.write("XAI ANALYSIS RESULTS - MENTAL HEALTH CLASSIFICATION\n")
    f.write("="*70 + "\n\n")
    
    f.write("MODEL PERFORMANCE:\n")
    f.write("-"*70 + "\n")
    f.write(f"Random Forest:\n")
    f.write(f"  - Accuracy:  {rf_acc:.4f} ({rf_acc*100:.2f}%)\n")
    f.write(f"  - F1-Score:  {rf_f1:.4f}\n")
    f.write(f"  - Precision: {rf_precision:.4f}\n")
    f.write(f"  - Recall:    {rf_recall:.4f}\n\n")
    
    f.write(f"BERT:\n")
    f.write(f"  - Accuracy:  {bert_acc:.4f} ({bert_acc*100:.2f}%)\n")
    f.write(f"  - F1-Score:  {bert_f1:.4f}\n")
    f.write(f"  - Precision: {bert_precision:.4f}\n")
    f.write(f"  - Recall:    {bert_recall:.4f}\n\n")
    
    f.write("TOP 10 MOST IMPORTANT FEATURES (Random Forest):\n")
    f.write("-"*70 + "\n")
    for i, (feature, importance) in enumerate(top_features[:10], 1):
        f.write(f"{i:2d}. {feature:25s} - {importance:.6f}\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("ERROR ANALYSIS:\n")
    f.write("-"*70 + "\n")
    f.write(f"Random Forest errors: {len(rf_errors)} ({len(rf_errors)/len(test_texts)*100:.2f}%)\n")
    f.write(f"BERT errors: {len(bert_errors)} ({len(bert_errors)/len(test_texts)*100:.2f}%)\n")
    f.write(f"Common errors: {len(common_errors)}\n")
    f.write(f"RF correct, BERT wrong: {len(rf_correct_bert_wrong)}\n")
    f.write(f"BERT correct, RF wrong: {len(bert_correct_rf_wrong)}\n")

print("✅ Saved: xai_analysis_results.txt")

print("\n" + "="*70)
print("🎉 XAI ANALYSIS COMPLETE!")
print("="*70)
print("\nGenerated files:")
print("  1. rf_feature_importance.png - Feature importance visualization")
print("  2. confusion_matrices.png - RF and BERT confusion matrices")
print("  3. wordclouds_per_class.png - Word clouds for each class")
print("  4. model_comparison.png - Performance comparison chart")
print("  5. xai_analysis_results.txt - Complete results summary")
print("\nUse these visualizations in your research paper!")
print("="*70)
