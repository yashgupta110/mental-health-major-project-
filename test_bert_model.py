"""
Test script to verify BERT model is correctly set up
"""

from transformers import BertTokenizer, BertForSequenceClassification
import torch

print("="*70)
print("TESTING BERT MODEL SETUP")
print("="*70)

# Model path
model_path = r"D:\major project\my work\bert"

try:
    # Load tokenizer
    print("\n1. Loading tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(model_path)
    print("    Tokenizer loaded successfully!")
    
    # Load model
    print("\n2. Loading model...")
    model = BertForSequenceClassification.from_pretrained(model_path)
    print("    Model loaded successfully!")
    
    # Check configuration
    print("\n3. Model Configuration:")
    print(f"   - Number of labels: {model.config.num_labels}")
    print(f"   - Hidden size: {model.config.hidden_size}")
    print(f"   - Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test prediction
    print("\n4. Testing prediction...")
    test_text = "I am feeling very anxious and stressed about everything"
    inputs = tokenizer(test_text, return_tensors='pt', truncation=True, max_length=128)
    
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
        prediction = probabilities.argmax(-1).item()
        confidence = probabilities[0][prediction].item()
    
    class_names = ['Stress', 'Depression', 'Bipolar', 'Personality', 'Anxiety']
    print(f"    Prediction: {class_names[prediction]}")
    print(f"    Confidence: {confidence*100:.2f}%")
    
    # Summary
    print("\n" + "="*70)
    print(" ALL TESTS PASSED!")
    print("="*70)
    print("\n Your BERT model is ready to use!")
    print(f"Model location: {model_path}")
    print(f" Accuracy: 82.77% (from your latest training)")
    print(f" Validation Loss: 0.714")
    print("\nNext steps:")
    print("  1. Use this model for predictions")
    print("  2. Implement XAI (SHAP, LIME, attention visualization)")
    print("  3. Write research paper")
    print("="*70)
    
except FileNotFoundError as e:
    print(f"\n ERROR: File not found!")
    print(f"   {e}")
    print("\n Solution:")
    print("   Make sure all files are in: D:\\major project\\my work\\bert_mental_health_final\\")
    print("   Required files:")
    print("     - model.safetensors")
    print("     - config.json")
    print("     - tokenizer_config.json")
    print("     - special_tokens_map.json")
    print("     - vocab.txt")
    
except Exception as e:
    print(f"\n ERROR: {e}")
    print("\nCheck that all model files are present and not corrupted.")
