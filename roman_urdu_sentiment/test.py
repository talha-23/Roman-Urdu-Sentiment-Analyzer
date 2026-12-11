from transformers import pipeline

# Yahan "./" ke baad apne model folder ka exact naam likhein (agar files direct isi folder mein hain toh sirf "." likhein)
model_path = "./models/saved/transformer_model" 

classifier = pipeline("sentiment-analysis", model=model_path)

sentences = [
    "Yeh service bohot zabardast hai, main bohot khush hoon!",
    "Delivery bohat late thi aur samaan bhi toota hua tha.",
    "Kal mausam aam dinon jaisa hi rahega.",
    "Product ki quality bilkul bekaar hai."
]

results = classifier(sentences)

for text, res in zip(sentences, results):
    print(f"Text: {text}")
    print(f"Prediction: {res['label']} (Confidence: {res['score']:.2%})\n")